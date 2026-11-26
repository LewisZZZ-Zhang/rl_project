"""Main model only: existing DP backbone and learned reference-stage progress + direct-actionRL."""
import bootstrap
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from pathlib import Path
import json,time,copy,numpy as np,torch
from torch import nn
from dataclasses import replace
from dp_model import VisualDiffusionPolicy
from semantic_policy import ProgressActionPolicy,progress_signal
from learned_progress import DemonstrationProgress
from rollout_video import RolloutVideo
from direct_env import DirectActionEnv
from forcevla_distance.environment import make_distance_env
from forcevla_distance.protocol import DistanceEpisode
ROOT=Path(__file__).resolve().parent.parent;O=ROOT/'output';O.mkdir(exist_ok=True)
run_config=json.loads((ROOT/'run-config.json').read_text()) if (ROOT/'run-config.json').exists() else {}
torch.set_num_threads(4);torch.manual_seed(42);D=torch.device('cuda:0')
rollout_controls=int(run_config.get('rollout_controls',512))
updates_per_stage=int(run_config.get('updates_per_stage',128))
minibatch_size=int(run_config.get('minibatch_size',32))
progress_enabled=bool(run_config.get('progress_enabled',True))
def save(n,x):
 p=O/(n+'.tmp');p.write_text(json.dumps(x,indent=2));p.replace(O/n)
def batch(obs):return tuple(torch.as_tensor(np.stack(z),device=D) for z in zip(*obs))
def snapshot(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def save_checkpoint(payload,name='main-checkpoint.pt'):
 temporary=O/(name+'.tmp');torch.save(payload,temporary);temporary.replace(O/name)
save('stage.json',dict(stage='initialize_progress' if progress_enabled else 'initialize_noVFE_ablation',model_device='CUDA',progress_enabled=progress_enabled))
sft=VisualDiffusionPolicy();ck=torch.load(ROOT/'assets/sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(ck['ema']);del ck;sft.to(D).eval()
for p in sft.parameters():p.requires_grad_(False)
progress_checkpoint=O/'progress-model.pt'
if progress_enabled:
 progress=DemonstrationProgress(sft).to(D).train()
 cache=torch.load(ROOT/'assets/bc-features.pt',map_location='cpu',weights_only=False)
 x=cache['features'][:,:533].reshape(200,200,533).to(D)
 progress.feature_mean.copy_(x.reshape(-1,533).mean(0));progress.feature_std.copy_(x.reshape(-1,533).std(0).clamp_min(.01))
 # Discard the cached query clock and scalar metric goal: neither enters progress.
 goals=[float(name.split('_d')[1].split('.h5')[0]) for name in cache['episodes']]
 texts=[f'Push the block {g:g} centimeters forward.' for g in goals]
 references={g:[i for i,v in enumerate(goals) if v==g] for g in set(goals)}
 slots=torch.linspace(0,199,16,device=D).long()
 params=[p for p in progress.parameters() if p.requires_grad];optim=torch.optim.AdamW(params,lr=3e-4,weight_decay=1e-4)
 generator=np.random.default_rng(42)
 progress_checkpoint=O/'progress-model.pt'
 if progress_checkpoint.exists():progress.load_state_dict(torch.load(progress_checkpoint,map_location=D,weights_only=False)['model'])
 for update in range(0 if progress_checkpoint.exists() else 4000):
  ids=generator.integers(0,200,64)
  refids=[int(generator.choice([j for j in references[goals[i]] if j!=i])) for i in ids]
  # Same terminal observation, different requested task/reference. These strict
  # distance-goal tasks are mutually exclusive; no metric-progress label is used.
  wrong_goals=[float(generator.choice([g for g in references if g!=goals[i]])) for i in ids]
  wrong_ids=[int(generator.choice(references[g])) for g in wrong_goals]
  times=generator.integers(0,200,(64,2));early=torch.tensor(times.min(1),device=D);late=torch.tensor(times.max(1),device=D);ids_t=torch.tensor(ids,device=D);ref_t=torch.tensor(refids,device=D)
  ref=x[ref_t][:,slots];instructions=[texts[i] for i in ids]
  context,text=progress.encode_reference(ref,instructions)
  left=progress.from_context(x[ids_t,early],context,text);right=progress.from_context(x[ids_t,late],context,text)
  first=progress.from_context(x[ids_t,0],context,text);last=progress.from_context(x[ids_t,199],context,text)
  ranking=nn.functional.relu(.05-(right.sigmoid()-left.sigmoid())).mean()
  endpoints=.5*(nn.functional.binary_cross_entropy_with_logits(first,torch.full_like(first,.05))+nn.functional.binary_cross_entropy_with_logits(last,torch.full_like(last,.95)))
  wrong_t=torch.tensor(wrong_ids,device=D)
  wrong_context,wrong_text=progress.encode_reference(x[wrong_t][:,slots],[texts[i] for i in wrong_ids])
  wrong_terminal=progress.from_context(x[ids_t,199],wrong_context,wrong_text)
  goal_condition=nn.functional.relu(.2-(last.sigmoid()-wrong_terminal.sigmoid())).mean()
  loss=ranking+endpoints+goal_condition
  optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);optim.step()
  if (update+1)%500==0:save('stage.json',dict(stage='shared_reference_progress_training',updates=update+1,planned=4000,ranking_loss=float(ranking.detach()),endpoint_loss=float(endpoints.detach()),goal_condition_loss=float(goal_condition.detach()),matched_terminal_progress=float(last.sigmoid().mean().detach()),wrong_goal_terminal_progress=float(wrong_terminal.sigmoid().mean().detach())))
 progress.eval()
 for p in progress.parameters():p.requires_grad_(False)
 contexts={}
 with torch.no_grad():
  for g in references:
   idx=references[g][0];contexts[g]=progress.encode_reference(x[idx:idx+1,slots],[texts[idx]])
 if not progress_checkpoint.exists():torch.save(dict(model=snapshot(progress),supervision='successfuldemonstrationorderandendpoints; no metricfraction/no querytimepercent',training_episodes=200),progress_checkpoint)
 # Keep the existing demonstration features/actions for joint PPO + demonstration
 # learning. Freeze the inherited visual encoder so cached features remain exact.
 bc_features=cache['features'].to(D);bc_actions=cache['actions'].to(D)
 bc_progress=torch.empty(40000,device=D)
 with torch.no_grad():
  for g in references:
   ids=torch.tensor([j for i in references[g] for j in range(i*200,(i+1)*200)],device=D)
   context,text=contexts[g]
   for selection in ids.split(256):
    n=len(selection)
    bc_progress[selection]=progress.from_context(bc_features[selection,:533],context.expand(n,-1,-1),text.expand(n,-1)).sigmoid()
 bcp=bc_progress.reshape(200,200);previous=torch.cat([bcp[:,:1],bcp[:,:-1]],dim=1).reshape(-1)
 bc_signals=progress_signal(bc_progress,previous)
 del cache,x,optim,params
else:
 # No progress model is constructed, loaded, trained or queried. Three zero
 # placeholders preserve the existing actor/critic width and BC initialization.
 cache=torch.load(ROOT/'assets/bc-features.pt',map_location='cpu',weights_only=False)
 bc_features=cache['features'].to(D);bc_actions=cache['actions'].to(D)
 bc_signals=torch.zeros((len(bc_features),3),device=D)
 del cache
 contexts={}
# Keep the noVFE initialization stream explicit; retain the original
# progress-enabled initialization path for existing deployments.
if not progress_enabled:torch.manual_seed(42)
init=torch.load(ROOT/'assets/bc.pt',map_location='cpu',weights_only=False)['policy'];policy=ProgressActionPolicy(sft,init).to(D);del init
# A continuation retains the trained policy and Adam state. A fresh main run
# initializes from BC, without any extra baseline rollout.
resume_path=ROOT/'assets/resume-policy.pt'
resume=torch.load(resume_path,map_location='cpu',weights_only=False) if resume_path.exists() else None
if resume is not None:policy.load_state_dict(resume['policy'])
# Precision-scale exploration changes the sampling distribution, while the
# actor continues to emit unconstrained full seven-dimensional actions.
initial_action_std=run_config.get('initial_action_std')
if initial_action_std is not None:
 with torch.no_grad():policy.logstd.copy_(torch.tensor(initial_action_std,device=D).log())
for p in policy.encoder.parameters():p.requires_grad_(False)
policy.encoder.eval()
env=DirectActionEnv(sft);env.prefix_steps=80
handoff_threshold=.8
last_progress=None;current_signal=None;vfe_calls=0;observed_progress=[]
no_progress_signal=torch.zeros((1,3),device=D)

def observe_signal(ob,reset=False):
 global last_progress,current_signal,vfe_calls
 if not progress_enabled:
  last_progress=None;current_signal=no_progress_signal;return current_signal
 if reset or env.t%4==0:
  with torch.no_grad():
   context,text=contexts[float(ob[3])];logit=progress.from_context(progress.features(batch([ob])),context,text);p=float(logit.sigmoid()[0])
  previous=p if reset or last_progress is None else last_progress
  current_signal=progress_signal(torch.tensor([p],device=D),torch.tensor([previous],device=D));last_progress=p;vfe_calls+=1;observed_progress.append(p)
 return current_signal

def should_handoff(ob):
 global vfe_calls
 with torch.no_grad():
  context,text=contexts[float(ob[3])];p=float(progress.from_context(progress.features(batch([ob])),context,text).sigmoid()[0])
 env.last_sft_progress=p;vfe_calls+=1
 return p>=handoff_threshold
env.sft_handoff_ready=should_handoff if progress_enabled else None
if not progress_enabled:
 save('ablation-contract.json',dict(progress_enabled=False,progress_model_constructed=False,progress_model_loaded=False,progress_inference_calls=0,policy_and_critic_progress_signal='three constantzero layout placeholders',policy_inputs=['visual','proprioception_and_clock','numeric_goal_distance'],RL_initialization='fresh existingBC' if not resume_path.exists() else 'continuation of noVFE ablation',SFT_prefix='actual frozenSFT execution fromnormalreset',stage_budget=rollout_controls*updates_per_stage))

def reset(family=None,goal=None,regime='train'):
 ob=env.reset(family,goal,regime);return ob,observe_signal(ob,True)

def evaluate(prefix):
 rows=[]
 for family in range(3):
  for goal in [5.,10.,15.,20.]:
   video_path=O/f'rollout-prefix{prefix}-{family}-{goal:g}cm.mp4'
   video=RolloutVideo(video_path,goal) if (family,goal) in [(0,5.),(2,10.)] else None
   env.frame_callback=video.write if video else None
   ob,s=reset(family,goal,'development');predictions=[]
   while True:
    predictions.append(dict(step=env.t,semantic_progress=last_progress))
    with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),s,True)
    ob,_,done,metric=env.step(a[0].cpu().numpy());s=observe_signal(ob)
    if done:break
   env.frame_callback=None
   if video:
    video.close()
    alias=O/f'rollout-{family}-{goal:g}cm.mp4';alias.unlink(missing_ok=True);os.link(video_path,alias)
   row=dict(family=family,goal=goal,metrics=metric,handoff={k:v for k,v in env.handoff.items() if k!='sft_calls'});rows.append(row)
   save(f'eval-prefix{prefix}-{family}-{goal}.json',dict(**row,semantic_progress=predictions,trace=env.trace,time=env.time,block_position=np.array(env.positions).tolist(),sft_calls_after_handoff=env.sft_calls-env.calls_at_handoff))
 return dict(max_prefix_controls=prefix,progress_trigger=handoff_threshold if progress_enabled else None,progress_enabled=progress_enabled,actual_prefix_controls=[r['handoff']['prefix_steps'] for r in rows],successes=int(sum(x['metrics']['success_1cm'] for x in rows)),episodes=12,mean_error_cm=float(np.mean([x['metrics']['mae_m'] for x in rows])*100),rows=rows)

actor_params=[p for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('critic.')]
critic_params=list(policy.critic.parameters())
opt=torch.optim.Adam(actor_params,lr=3e-6,eps=1e-5)
critic_opt=torch.optim.Adam(critic_params,lr=3e-4,eps=1e-5)
if resume is not None:
 if 'critic_optimizer' in resume:
  opt.load_state_dict(resume['optimizer']);critic_opt.load_state_dict(resume['critic_optimizer'])
 else:
  # Migrate the legacy joint Adam moments by parameter identity. The critic
  # starts its own optimizer, so actor KL backtracking cannot freeze it.
  legacy_opt=torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],eps=1e-5)
  legacy_opt.load_state_dict(resume['optimizer'])
  for p in actor_params:
   if p in legacy_opt.state:opt.state[p]=legacy_opt.state[p]
  del legacy_opt
for group in opt.param_groups:group['lr']=float(run_config.get('actor_learning_rate',group['lr']))
for group in critic_opt.param_groups:group['lr']=float(run_config.get('critic_learning_rate',group['lr']))
if initial_action_std is not None:opt.state.pop(policy.logstd,None)
prior_controls=int(resume.get('total_RL_controls',resume['update']*512)) if resume is not None else 0
prior_prefix=int(run_config.get('initial_max_prefix_controls',resume['prefix'] if resume is not None else 80))
curriculum=[(int(cap),float(trigger)) for cap,trigger in run_config.get('curriculum',[(80,.8),(64,.65),(48,.5),(24,.3),(0,0.)])]
start_stage=next(i for i,(cap,_) in enumerate(curriculum) if cap==prior_prefix)
# At most two stages per finite allocation; the native advance gate is unchanged.
planned_stages=curriculum[start_stage:start_stage+int(run_config.get('max_stages_per_job',2))]
if resume is not None:
 if 'torch_rng_state' in resume:torch.set_rng_state(resume['torch_rng_state'])
 if 'cuda_rng_state' in resume:torch.cuda.set_rng_state(resume['cuda_rng_state'])
 if 'env_rng_state' in resume:env.rng.bit_generator.state=resume['env_rng_state']
del resume
stages=[];completed_additional_controls=0
save('stage.json',dict(stage='direct_action_RL_sampling',progress_model_resumed=progress_enabled and progress_checkpoint.exists(),progress_enabled=progress_enabled,max_prefix_controls=prior_prefix,initial_progress_trigger=planned_stages[0][1],continuation=resume_path.exists(),prior_RL_controls=prior_controls,initial_latent_action_std=policy.logstd.exp().detach().cpu().tolist(),rollout_controls=rollout_controls,updates_per_stage=updates_per_stage,minibatch_size=minibatch_size))
for prefix,handoff_threshold in planned_stages:
 env.prefix_steps=prefix;ob,s=reset()
 for update in range(updates_per_stage):
  started=time.monotonic();buf=[]
  for _ in range(rollout_controls):
   with torch.no_grad():
    features=policy.cache_features(*batch([ob]));dist,v=policy.from_cache_signal(features,s)
    z=dist.sample();a=z.tanh();log=policy.log_prob(dist,z)
   nextob,reward,done,metric=env.step(a[0].cpu().numpy());buf.append((features[0].detach(),s[0].detach(),z[0].detach(),float(log[0]),float(v[0]),reward,done))
   ob=nextob;s=observe_signal(ob)
   if done:ob,s=reset()
  with torch.no_grad():nv=float(policy.with_signal(batch([ob]),s)[1][0])
  adv=np.zeros(rollout_controls,np.float32);gae=0
  for i in reversed(range(rollout_controls)):
   keep=1-float(buf[i][6]);delta=buf[i][5]+.99*nv*keep-buf[i][4];gae=delta+.99*.95*keep*gae;adv[i]=gae;nv=buf[i][4]
  returns=torch.tensor(adv+np.array([b[4] for b in buf],np.float32),device=D);advantages=torch.tensor((adv-adv.mean())/(adv.std()+1e-8),device=D)
  rollout_features=torch.stack([b[0] for b in buf])
  zs=torch.stack([b[2] for b in buf]);signals=torch.stack([b[1] for b in buf]);oldlogs=torch.tensor([b[3] for b in buf],device=D)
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
    actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean();demo_ids=torch.randint(len(bc_features),(128,),device=D)
    demo_dist,_=policy.from_cache_signal(bc_features[demo_ids],bc_signals[demo_ids])
    demo_loss=(demo_dist.mean.tanh()-bc_actions[demo_ids]).square().sum(-1).mean()
    loss=actor+demo_loss-.001*dist.entropy().sum(-1).mean()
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
  torch.cuda.synchronize();save('rl-progress.json',dict(prefix=prefix,update=update+1,RL_controls=(update+1)*rollout_controls,seconds_per_update=time.monotonic()-started,VFE_calls=vfe_calls,handoff_progress_trigger=handoff_threshold,latest_actual_prefix=env.handoff['prefix_steps'],last_semantic_progress=last_progress,progress_min=min(observed_progress) if observed_progress else None,progress_max=max(observed_progress) if observed_progress else None,approximate_KL=kl,proposed_post_update_KL=post_kl,accepted_optimizer_steps=accepted_steps,rejected_optimizer_steps=rejected_steps,learning_rate=opt.param_groups[0]['lr'],demonstration_action_loss=float(demo_loss.detach()),actor_loss=float(actor.detach()),value_loss=critic_loss_after,critic_loss_before=critic_loss_before,critic_loss_after=critic_loss_after,critic_learning_rate=critic_opt.param_groups[0]['lr']))
  if (update+1)%8==0:save_checkpoint(dict(policy=snapshot(policy),optimizer=opt.state_dict(),critic_optimizer=critic_opt.state_dict(),prefix=prefix,update=update+1,total_RL_controls=prior_controls+completed_additional_controls+(update+1)*rollout_controls,torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),env_rng_state=env.rng.bit_generator.state))
 completed_additional_controls+=updates_per_stage*rollout_controls
 result=evaluate(prefix)
 stage_checkpoint=O/f'checkpoint-prefix{prefix}.pt'
 stage_checkpoint.unlink(missing_ok=True);os.link(O/'main-checkpoint.pt',stage_checkpoint)
 result['checkpoint']=stage_checkpoint.name
 stages.append(result);save('curriculum.json',stages)
 if result['successes']<10:break
save('result.json',dict(status='completed',method='jointdemonstration-actionloss anddirectactionPPO; ' + ('sharedlearnedSFTprefixhandoff' if progress_enabled else 'noVFE ablation withactualSFTprefix and fixedcontrolcaps'),main_model_only=run_config.get('main_model_only',True),progress_enabled=progress_enabled,seed=42,stages=stages,run_config=run_config,continued_from_checkpoint=resume_path.exists(),prior_RL_controls=prior_controls,additional_RL_controls=completed_additional_controls,total_RL_controls=prior_controls+completed_additional_controls,progress_definition='sharedreferenceandinstructionconditionedstageprogress' if progress_enabled else 'ablated: no progress model or progress inputs; zero layout placeholders only',VFE_calls=vfe_calls,scope=('Sharedstageprogress enableshandoff, ' if progress_enabled else 'Progress entirelydisabled; SFTcontrolcap handoff, ')+ 'no truth-basedreset/handoff. Configured learnedhandoff/cap and curriculum; advanceonlyafternative10/12. Initialhandoff correction is declaredin run_config; weakprogressisnotcalibratedphysicalfraction. Configuredrollout/updatebudget perstage; directactor initialized from BC or continued with full policy/Adam checkpoint; joint demonstration action loss; pretrained visualencoder frozen for exact cachedfeatures. Native200controlhorizon/scorer unchanged; reward adds persistent distance/lateral cost. Criticfitsrollouts withindependentAdam/LR/gradientclipping; actorPPO rejects KL-violating proposed updates; frozen-encoder rollout features reused for optimization.'))
env.close()
