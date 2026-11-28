import os,sys,time,json,copy
from pathlib import Path
from warp_env import WarpEnv,torch,B
BASE=Path(os.environ['BC_WORKSPACE']);sys.path.insert(0,str(BASE/'source'))
from joint_common import load_models,snapshot
O=B/'output'
def save(name,data):
 p=O/(name+'.tmp');p.write_text(json.dumps(data,indent=2));p.replace(O/name)
def main():
 torch.set_num_threads(4);torch.manual_seed(42);_,policy=load_models();policy.load_state_dict(torch.load(BASE/'output/joint-bc.pt',map_location='cuda',weights_only=False)['policy']);policy.freeze_text()
 for p in policy.encoder.parameters():p.requires_grad_(False)
 policy.encoder.eval()
 with torch.no_grad():policy.logstd.fill_(float(torch.tensor(.1).log()))
 cache=torch.load(BASE/'output/joint-bc-features.pt',map_location='cpu',weights_only=False);train=cache['train'];bf=cache['features'][train].cuda();ba=cache['actions'][train].cuda();bt=cache['tasks'][train].cuda();groups=[torch.where(bt==i)[0] for i in range(3)];del cache
 ap=[p for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('critic.')];cp=list(policy.critic.parameters());ao=torch.optim.Adam(ap,lr=3e-6,eps=1e-5);co=torch.optim.Adam(cp,lr=3e-4,eps=1e-5)
 envs=[WarpEnv(t,128) for t in range(3)];horizon=32;updates=32;controls=0
 save('ppo-protocol.json',dict(parallel_environments=384,per_task=128,rollout_length=32,rollout_controls=12288,updates=updates,total_controls=393216,algorithm='PPO with per-world GAE',gamma=.99,gae_lambda=.95,actor_lr=3e-6,critic_lr=3e-4,minibatch=512,epochs=2,BC_weight=[1.,.1],initialization='same joint-bc.pt as SAC',renderer='Warp, visual geometry group1',evaluation='native MuJoCo original instructions and scoring after training'))
 def features():
  return torch.cat([torch.cat([policy.cache_features(*tuple(x if isinstance(x,list) else x for x in ob)) for ob in [e.observe()]],0) for e in envs],0)
 start=time.monotonic()
 for update in range(updates):
  begin=time.monotonic();fs=[];zs=[];logs=[];vs=[];rs=[];ds=[];counts=[0]*3;succ=[0]*3
  for step in range(horizon):
   with torch.no_grad():
    f=features();dist,value=policy.from_cache_signal(f);z=dist.sample();a=z.tanh();log=policy.log_prob(dist,z)
   rewards=[];dones=[]
   for task,e in enumerate(envs):
    r,d=e.control(a[task*128:(task+1)*128]);rewards.append(r.clone());dones.append(d.clone());counts[task]+=int(d.sum());succ[task]+=int(r.sum());e.reset(torch.where(d)[0])
   fs.append(f);zs.append(z);logs.append(log);vs.append(value);rs.append(torch.cat(rewards));ds.append(torch.cat(dones));controls+=384
  torch.cuda.synchronize();sampling=time.monotonic()-begin
  with torch.no_grad():nv=policy.from_cache_signal(features())[1]
  gae=torch.zeros(384,device='cuda');advs=[]
  for t in range(horizon-1,-1,-1):
   keep=(~ds[t]).float();delta=rs[t]+.99*nv*keep-vs[t];gae=delta+.99*.95*keep*gae;advs.append(gae);nv=vs[t]
  advantages=torch.stack(list(reversed(advs))).flatten();returns=advantages+torch.stack(vs).flatten();advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
  f=torch.cat(fs);z=torch.cat(zs);oldlog=torch.cat(logs);n=len(f)
  for _ in range(2):
   for ids in torch.randperm(n,device='cuda').split(512):
    value=policy.from_cache_signal(f[ids])[1];vl=.5*(value-returns[ids]).square().mean();co.zero_grad();vl.backward();torch.nn.utils.clip_grad_norm_(cp,1.);co.step()
  before=[p.detach().clone() for p in ap];optimizer_before=copy.deepcopy(ao.state_dict());weight=1.-.9*update/(updates-1);stop=False
  for _ in range(2):
   for ids in torch.randperm(n,device='cuda').split(512):
    dist,_=policy.from_cache_signal(f[ids]);lp=policy.log_prob(dist,z[ids]);diff=lp-oldlog[ids];ratio=diff.exp()
    if float((ratio-1-diff).mean().detach())>.03:stop=True;break
    actor=-torch.minimum(ratio*advantages[ids],ratio.clamp(.8,1.2)*advantages[ids]).mean()
    bi=torch.cat([g[torch.randint(len(g),(43 if k<2 else 42,),device='cuda')] for k,g in enumerate(groups)]);bd,_=policy.from_cache_signal(bf[bi]);bc=(bd.mean.tanh()-ba[bi]).square().sum(-1).mean();entropy=-policy.log_prob(dist,dist.rsample()).mean();loss=actor+weight*bc-.001*entropy
    ao.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(ap,.5);ao.step()
   if stop:break
  with torch.no_grad():
   dist,_=policy.from_cache_signal(f);diff=policy.log_prob(dist,z)-oldlog;kl=float((diff.exp()-1-diff).mean())
  rolled=not (kl<=.03)
  if rolled:
   with torch.no_grad():
    for p,v in zip(ap,before):p.copy_(v)
   ao.load_state_dict(optimizer_before)
   for g in ao.param_groups:g['lr']=max(3e-7,g['lr']*.8)
  torch.save(dict(policy=snapshot(policy),optimizer=ao.state_dict(),critic_optimizer=co.state_dict(),controls=controls,update=update+1),O/'warp-checkpoint.tmp');(O/'warp-checkpoint.tmp').replace(O/'warp-checkpoint.pt')
  save('ppo-progress.json',dict(update=update+1,controls=controls,parallel_environments=384,sampling_controls_per_second=12288/sampling,update_seconds=time.monotonic()-begin,total_seconds=time.monotonic()-start,task_completed_episodes=counts,task_successful_episodes=succ,KL=kl,actor_rollback=rolled,BC_weight=weight))
if __name__=='__main__':main()
