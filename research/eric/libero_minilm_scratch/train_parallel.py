from parallel_env import ParallelEnv
from joint_common import *
import time,copy,os

def main():
 torch.set_num_threads(4);torch.manual_seed(42)
 sft,policy=load_models();policy.load_state_dict(torch.load(O/'joint-bc.pt',map_location=D,weights_only=False)['policy']);policy.freeze_text()
 with torch.no_grad():policy.logstd.copy_(torch.tensor([.10]*7,device=D).log())
 cache=torch.load(O/'joint-bc-features.pt',map_location='cpu',weights_only=False)
 for p in policy.encoder.parameters():p.requires_grad_(False)
 policy.encoder.eval()
 train=cache['train'];features=cache['features'][train];actions=cache['actions'][train];taskids=cache['tasks'][train]
 bc_features=features.to(D);bc_actions=actions.to(D)
 groups=[torch.where(taskids==i)[0].to(D) for i in range(3)]
 del cache,features,actions
 actor_params=[p for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('critic.')];critic_params=list(policy.critic.parameters())
 opt=torch.optim.Adam(actor_params,lr=3e-6,eps=1e-5);critic_opt=torch.optim.Adam(critic_params,lr=3e-4,eps=1e-5)
 env=JointEnv(policy,None);vec=ParallelEnv(policy,None,12);zero=torch.zeros((1,3),device=D)
 rollout_controls=4096;updates_per_stage=32;minibatch_size=256;prefix_successes=0
 save('ppo-protocol.json',dict(version='actor-only-ppo-v2',initial_latent_std=[.1]*7,BC_weight_start=1.,BC_weight_end=.1,BC_schedule='linear over32 updates',entropy='Monte Carlo entropy of tanh-squashed action distribution',actor_lr=3e-6,critic_lr=3e-4,rollout=4096,updates=32,parallel_environments=12,gamma=.99,gae_lambda=.95,scope='joint main-model tuning; not a single-factor comparison'))
 episode_returns=np.zeros(12);episode_lengths=np.zeros(12,dtype=int)
 
 def batch(obs):return tuple(list(z) if i==3 else torch.as_tensor(np.stack(z),device=D) for i,z in enumerate(zip(*obs)))
 def observe_signal(ob):return zero
 def reset():
  global prefix_successes
  while True:
   ob=env.reset()
   if not env.done:return ob,zero
   prefix_successes+=1
   save('prefix-successes.json',dict(episodes_succeeded_before_RL=prefix_successes))
 def save_checkpoint(payload):
  tmp=O/'main-checkpoint.tmp';torch.save(payload,tmp);tmp.replace(O/'main-checkpoint.pt')
 def evaluate(prefix):
  rows=[]
  for task in range(3):
   for initial in range(50):
    video=JointVideo(O/f'rollout-prefix{prefix}-task{task}-init{initial}.mp4',TEXTS[task]) if initial in [30,31,32] else None
    env.video=video;ob=env.reset(task,initial)
    while not env.done:
     with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),None,True)
     ob,_,_,_=env.step(a[0].cpu().numpy())
    if video:video.close()
    env.video=None
    row=dict(task=task,instruction=TEXTS[task],initial_state=initial,success=env.success,actual_SFT_controls=env.handoff,RL_controls=sum(t['phase']=='rl' for t in env.trace),total_controls=env.t)
    rows.append(row);save(f'eval-prefix{prefix}-task{task}-init{initial}.json',dict(**row,trace=env.trace))
  return dict(prefix=prefix,episodes=len(rows),successes=sum(r['success'] for r in rows),by_task={str(i):dict(successes=sum(r['success'] for r in rows if r['task']==i),episodes=50,heldout_successes=sum(r['success'] for r in rows if r['task']==i and r['initial_state']>=40),heldout_episodes=10) for i in range(3)},rows=rows)
 stages=[];completed_additional_controls=0;prior_controls=0
 for prefix in [0]:
  env.prefix=prefix;vec.prefix=prefix;vec.reset(list(range(12)))
  first_update=0
  for update in range(first_update,updates_per_stage):
   started=time.monotonic();trajectories=[[] for _ in range(12)];collected=0
   bc_weight=1.-.9*update/max(1,updates_per_stage-1);task_episodes=[0]*3;task_successes=[0]*3;task_steps=[0]*3;action_deviations=[]
   while collected<rollout_controls:
    # Rotate the final partial batch so no task gets the extra controls repeatedly.
    count=min(12,rollout_controls-collected);ids=[(i+update*4)%12 for i in range(count)]
    with torch.no_grad():
     features=policy.cache_features(*vec.batch(ids));dist,v=policy.from_cache_signal(features)
     z=dist.sample();a=z.tanh();log=policy.log_prob(dist,z)
    rewards,dones=vec.step(ids,a.cpu().numpy())
    action_deviations.append((a-dist.mean.tanh()).detach())
    for k,i in enumerate(ids):
     episode_returns[i]+=rewards[k];episode_lengths[i]+=1;task_steps[i%3]+=1
     if dones[k]:
      task_episodes[i%3]+=1;task_successes[i%3]+=int(episode_returns[i]>0);episode_returns[i]=0;episode_lengths[i]=0
    for k,i in enumerate(ids):trajectories[i].append((features[k].detach(),z[k].detach(),float(log[k]),float(v[k]),rewards[k],dones[k]))
    collected+=len(ids)
   sample_seconds=time.monotonic()-started
   with torch.no_grad():next_values=policy.with_signal(vec.batch(list(range(12))))[1].cpu().numpy()
   flat=[];advs=[]
   for i,tr in enumerate(trajectories):
    gae=0.;nv=float(next_values[i]);local=[]
    for item in reversed(tr):
     keep=1-float(item[5]);delta=item[4]+.99*nv*keep-item[3];gae=delta+.99*.95*keep*gae;local.append(gae);nv=item[3]
    flat.extend(tr);advs.extend(reversed(local))
   adv=torch.tensor(advs,device=D,dtype=torch.float32)
   returns=adv+torch.tensor([x[3] for x in flat],device=D)
   advantages=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
   rollout_features=torch.stack([x[0] for x in flat]);zs=torch.stack([x[1] for x in flat]);oldlogs=torch.tensor([x[2] for x in flat],device=D);signals=torch.zeros((rollout_controls,3),device=D)
   # Fit the value head independently on this actual rollout. Its input is
   # detached from the actor, and its step/gradient scale is independent of KL.
   with torch.no_grad():
    _,before_values=policy.from_cache_signal(rollout_features,signals)
    critic_loss_before=float((before_values-returns).square().mean())
   for critic_epoch in range(2):
    for value_ids in torch.randperm(rollout_controls,device=D).split(minibatch_size):
     _,values=policy.from_cache_signal(rollout_features[value_ids],signals[value_ids])
     vl=(values-returns[value_ids]).square().mean()
     critic_opt.zero_grad();(.5*vl).backward();nn.utils.clip_grad_norm_(critic_params,1.);critic_opt.step()
   with torch.no_grad():
    _,after_values=policy.from_cache_signal(rollout_features,signals)
    critic_loss_after=float((after_values-returns).square().mean())
   accepted_steps=0;rejected_steps=0;post_kl=0.
   stop=False;demo_loss=torch.zeros((),device=D);actor=demo_loss
   for epoch in range(2):
    for ids in torch.randperm(rollout_controls,device=D).split(minibatch_size):
     dist,_=policy.from_cache_signal(rollout_features[ids],signals[ids]);logs=policy.log_prob(dist,zs[ids]);diff=logs-oldlogs[ids];ratio=diff.exp();kl=float(((ratio-1)-diff).mean().detach())
     if kl>.03:stop=True;break
     actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean();demo_ids=torch.cat([g[torch.randint(len(g),(43 if k<2 else 42,),device=D)] for k,g in enumerate(groups)])
     demo_features=bc_features[demo_ids]
     demo_dist,_=policy.from_cache_signal(demo_features)
     demo_loss=(demo_dist.mean.tanh()-bc_actions[demo_ids]).square().sum(-1).mean()
     entropy_action=-policy.log_prob(dist,dist.rsample()).mean()
     loss=actor+bc_weight*demo_loss-.001*entropy_action
     if not torch.isfinite(loss):raise RuntimeError('Nonfinite main-model trainingloss')
     # Enforce the KL limit after the proposed update; a pre-update early stop
     # alone permits a single minibatch to leave the trust region.
     trainable=actor_params
     before=[p.detach().clone() for p in trainable];optimizer_before=copy.deepcopy(opt.state_dict())
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(trainable,.5);opt.step()
     with torch.no_grad():
      proposed,_=policy.from_cache_signal(rollout_features,signals)
      proposed_diff=policy.log_prob(proposed,zs)-oldlogs
      post_kl=float((proposed_diff.exp()-1-proposed_diff).mean())
     if not np.isfinite(post_kl) or post_kl>.03:
      with torch.no_grad():
       for parameter,old_parameter in zip(trainable,before):parameter.copy_(old_parameter)
      opt.load_state_dict(optimizer_before)
      for group in opt.param_groups:group['lr']=max(3e-7,group['lr']*.8)
      rejected_steps+=1;stop=True;break
     accepted_steps+=1
     del before,optimizer_before
    if stop:break
   torch.cuda.synchronize();save('rl-progress.json',dict(prefix=prefix,update=update+1,RL_controls=(update+1)*rollout_controls,seconds_per_update=time.monotonic()-started,VFE_calls=0,parallel_environments=12,sampling_seconds=sample_seconds,sampling_controls_per_second=rollout_controls/sample_seconds,latest_actual_prefix=prefix,prefix_successes=prefix_successes,approximate_KL=kl,proposed_post_update_KL=post_kl,accepted_optimizer_steps=accepted_steps,rejected_optimizer_steps=rejected_steps,learning_rate=opt.param_groups[0]['lr'],demonstration_action_loss=float(demo_loss.detach()),BC_weight=bc_weight,latent_std=policy.logstd.detach().clamp(-4,1).exp().cpu().tolist(),sampled_action_noise_rms=torch.cat(action_deviations).square().mean(0).sqrt().cpu().tolist(),task_rollout_controls=task_steps,task_completed_episodes=task_episodes,task_successful_episodes=task_successes,actor_loss=float(actor.detach()),value_loss=critic_loss_after,critic_loss_before=critic_loss_before,critic_loss_after=critic_loss_after,critic_learning_rate=critic_opt.param_groups[0]['lr']))
   if (update+1)%1==0:save_checkpoint(dict(policy=snapshot(policy),optimizer=opt.state_dict(),critic_optimizer=critic_opt.state_dict(),prefix=prefix,update=update+1,total_RL_controls=prior_controls+completed_additional_controls+(update+1)*rollout_controls,torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),env_rng_state=env.rng.bit_generator.state))
  completed_additional_controls+=updates_per_stage*rollout_controls
  result=evaluate(prefix)
  name=O/f'checkpoint-prefix{prefix}.pt';os.link(O/'main-checkpoint.pt',name)
  result['checkpoint']=name.name;stages.append(result);save('curriculum.json',stages)
 save('result.json',dict(status='completed',shared_language_policy=True,tasks=TEXTS,stages=stages,additional_RL_controls=completed_additional_controls,curriculum_success_gate=None,VFE_calls=0,scalar_goal_input=False,push_replay=False))
 vec.close();env.close()

if __name__=='__main__':main()
