"""BC-initialized SAC with same-episode future HER through existing text input."""
import os,sys,json,time,copy,traceback,multiprocessing as mp
from pathlib import Path
from collections import deque
import numpy as np
BASE=Path(os.environ['BC_WORKSPACE']);OUT=Path(os.environ['SAC_OUTPUT'])
sys.path.insert(0,str(BASE/'source'))

def write(name,data):
 p=OUT/(name+'.tmp');p.write_text(json.dumps(data,indent=2));p.replace(OUT/name)

def achieved(env):
 native=env.env.env
 joints=(native.get_object('microwave_1').joints if env.task==1 else native.object_sites_dict['wooden_cabinet_1_top_region'].joints)
 assert len(joints)==1, joints
 return float(native.sim.data.qpos[native.sim.model.get_joint_qpos_addr(joints[0])])

def worker(conn,rank):
 from joint_common import JointEnv,torch
 torch.set_num_threads(1);env=JointEnv(None,None);env.rng=np.random.default_rng(8400+rank)
 try:
  while True:
   cmd,a=conn.recv()
   if cmd=='close':break
   if cmd=='reset':
    ob=env.reset(task=rank%3);conn.send((True,(ob,env.done,achieved(env))))
   else:
    ob,r,done,info=env.step(a);conn.send((True,(ob,r,done,achieved(env))))
 except BaseException:conn.send((False,traceback.format_exc()))
 finally:env.close()

def goal(task,q):
 unit=.01 if task==1 else .001
 value=round(float(q)/unit)*unit
 text=(f'Move the microwave door to a hinge angle of {value:.2f} radians.' if task==1 else f'Move the top drawer to a joint position of {value:.3f} meters.')
 return value,text,2*unit

class Replay:
 def __init__(self):self.episodes=deque();self.size=0
 def add(self,rows,task):
  f,a,n,r,d,q=zip(*rows)
  ep=dict(f=np.stack(f),a=np.stack(a),n=np.stack(n),r=np.array(r),d=np.array(d),q=np.array(q),task=task)
  self.episodes.append(ep);self.size+=len(rows)
  while self.size>160000:self.size-=len(self.episodes.popleft()['r'])
 def sample(self,count,rng):
  eps=list(self.episodes);lengths=np.array([len(e['r']) for e in eps]);cum=lengths.cumsum();picks=rng.integers(cum[-1],size=count);ei=np.searchsorted(cum,picks,side='right');ts=picks-np.r_[0,cum[:-1]][ei]
  fs=[];ns=[];aa=[];rr=[];dd=[];texts=[];herids=[]
  for k,(eidx,t) in enumerate(zip(ei,ts)):
   e=eps[eidx];f=e['f'][t].copy();n=e['n'][t].copy();r=float(e['r'][t]);d=bool(e['d'][t])
   if rng.random()<.8:
    future=int(rng.integers(t,len(e['r'])));g,text,tol=goal(e['task'],e['q'][future]);r=float(abs(e['q'][t]-g)<=tol)
    # Original-goal success does not terminate a different HER goal.
    d=bool(r or n[533]>=1.-1e-6);texts.append(text);herids.append(k)
   fs.append(f);ns.append(n);aa.append(e['a'][t]);rr.append(r);dd.append(d)
  return np.stack(fs),np.stack(ns),np.stack(aa),np.array(rr,np.float32),np.array(dd,np.float32),herids,texts

def main():
 from joint_common import torch,nn,D,load_models,JointEnv,JointVideo,TEXTS,snapshot
 torch.set_num_threads(4);torch.manual_seed(42);rng=np.random.default_rng(42)
 _,policy=load_models();policy.load_state_dict(torch.load(BASE/'output/joint-bc.pt',map_location=D,weights_only=False)['policy']);policy.freeze_text()
 for p in policy.encoder.parameters():p.requires_grad_(False)
 for p in policy.critic.parameters():p.requires_grad_(False)
 policy.encoder.eval()
 with torch.no_grad():policy.logstd.fill_(np.log(.1))
 class Q(nn.Module):
  def __init__(self):
   super().__init__();self.state=copy.deepcopy(policy.proprio);self.head=nn.Sequential(nn.Linear(903,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,1))
  def forward(self,f,a):return self.head(torch.cat([f[:,:512],self.state(f[:,512:534]),f[:,534:],a],-1)).squeeze(-1)
 qs=nn.ModuleList([Q(),Q()]).to(D);targets=copy.deepcopy(qs)
 for p in targets.parameters():p.requires_grad_(False)
 actorpars=[p for p in policy.parameters() if p.requires_grad];ao=torch.optim.Adam(actorpars,lr=3e-5);qo=torch.optim.Adam(qs.parameters(),lr=3e-4)
 logalpha=torch.tensor(np.log(.01),device=D,dtype=torch.float32,requires_grad=True);alphaopt=torch.optim.Adam([logalpha],lr=3e-4)
 cache=torch.load(BASE/'output/joint-bc-features.pt',map_location='cpu',weights_only=False);train=cache['train'];bcf=cache['features'][train].to(D);bca=cache['actions'][train].to(D);tasks=cache['tasks'][train].to(D);groups=[torch.where(tasks==i)[0] for i in range(3)];del cache
 nenv=12;budget=int(os.environ.get('SAC_CONTROLS','131072'));ctx=mp.get_context('spawn');conns=[];procs=[]
 def recv(i):
  ok,value=conns[i].recv()
  if not ok:raise RuntimeError(value)
  return value
 def batch(obs):return tuple(list(z) if i==3 else torch.as_tensor(np.stack(z),device=D) for i,z in enumerate(zip(*obs)))
 for rank in range(nenv):
  a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,rank),daemon=True);p.start();b.close();conns.append(a);procs.append(p)
 obs=[None]*nenv;pending=[[] for _ in range(nenv)];replay=Replay()
 def reset(ids):
  for i in ids:conns[i].send(('reset',None))
  for i in ids:
   ob,done,q=recv(i)
   while done:conns[i].send(('reset',None));ob,done,q=recv(i)
   obs[i]=ob
 reset(range(nenv))
 protocol=dict(algorithm='SAC+future HER+BC auxiliary loss',actor='unchanged 896-512-512-7; visual512/state128/text256',critic='independent twin Q; each 903-512-512-1 and state22-128-128',initialization='joint-bc.pt; same baseline as PPO',parallel_envs=nenv,controls=budget,batch=256,gradient_updates_per_12_controls=1,warmup_controls=4096,HER_fraction=.8,gamma=.99,tau=.005,actor_lr=3e-5,critic_lr=3e-4,initial_alpha=.01,target_entropy=-7,BC_weight=[1.,.1],HER_goal='same-episode future joint position expressed as text; replace current and next embeddings together',HER_tolerance={'drawer_m':.002,'microwave_rad':.02},original_reward='native LIBERO 0/1',evaluation='original fixed instructions; native scoring; 150 initial states; no HER at evaluation',scope='new numeric goal phrases learned during RL, not a pure algorithm-only comparison')
 write('protocol.json',protocol);start=time.monotonic();updates=0;success=[0]*3;episodes=[0]*3;collected=0;lastreport=0
 try:
  while collected<budget:
   ids=list(range(min(nenv,budget-collected)))
   with torch.no_grad():
    f=policy.cache_features(*batch([obs[i] for i in ids]));dist,_=policy.from_cache_signal(f);act=dist.sample().tanh()
   actions=act.cpu().numpy()
   for i,a in zip(ids,actions):conns[i].send(('step',a))
   results=[recv(i) for i in ids];nextobs=[r[0] for r in results]
   with torch.no_grad():nf=policy.cache_features(*batch(nextobs)).cpu().numpy()
   fc=f.cpu().numpy();dones=[]
   for k,i in enumerate(ids):
    ob,r,done,q=results[k];obs[i]=ob;pending[i].append((fc[k],actions[k],nf[k],r,done,q))
    if done:
     replay.add(pending[i],i%3);pending[i]=[];episodes[i%3]+=1;success[i%3]+=int(r>0);dones.append(i)
   reset(dones);collected+=len(ids)
   if collected>=4096 and replay.size>=256:
    ff,nnf,aa,rr,dd,hids,texts=replay.sample(256,rng)
    ff=torch.tensor(ff,device=D);nnf=torch.tensor(nnf,device=D);aa=torch.tensor(aa,device=D);rr=torch.tensor(rr,device=D);dd=torch.tensor(dd,device=D)
    if hids:
     with torch.no_grad():emb=policy.encode_text(texts)
     ff[hids,534:]=emb;nnf[hids,534:]=emb
    with torch.no_grad():
     nd,_=policy.from_cache_signal(nnf);z=nd.rsample();na=z.tanh();lp=policy.log_prob(nd,z)
     target=rr+.99*(1-dd)*(torch.minimum(targets[0](nnf,na),targets[1](nnf,na))-logalpha.exp()*lp)
    qloss=sum((q(ff,aa)-target).square().mean() for q in qs);qo.zero_grad();qloss.backward();qo.step()
    for p in qs.parameters():p.requires_grad_(False)
    dist,_=policy.from_cache_signal(ff);z=dist.rsample();a=z.tanh();lp=policy.log_prob(dist,z)
    demoids=torch.cat([g[torch.randint(len(g),(43 if k<2 else 42,),device=D)] for k,g in enumerate(groups)])
    bd,_=policy.from_cache_signal(bcf[demoids]);bc=(bd.mean.tanh()-bca[demoids]).square().sum(-1).mean();weight=1.-.9*collected/budget
    aloss=(logalpha.exp().detach()*lp-torch.minimum(qs[0](ff,a),qs[1](ff,a))).mean()+weight*bc
    ao.zero_grad();aloss.backward();ao.step()
    for p in qs.parameters():p.requires_grad_(True)
    tloss=-(logalpha*(lp.detach()-7)).mean();alphaopt.zero_grad();tloss.backward();alphaopt.step()
    with torch.no_grad():
     for q,t in zip(qs.parameters(),targets.parameters()):t.lerp_(q,.005)
    updates+=1
    if updates==1 or collected-lastreport>=4096 or collected==budget:
     torch.cuda.synchronize();write('progress.json',dict(controls=collected,updates=updates,replay_size=replay.size,seconds=time.monotonic()-start,controls_per_second=collected/(time.monotonic()-start),task_completed_episodes=episodes,task_successes=success,actor_loss=float(aloss.detach()),critic_loss=float(qloss.detach()),alpha=float(logalpha.exp().detach()),BC_loss=float(bc.detach()),BC_weight=weight))
     torch.save(dict(policy=snapshot(policy),qs=qs.state_dict(),targets=targets.state_dict(),actor_optimizer=ao.state_dict(),q_optimizer=qo.state_dict(),logalpha=logalpha.detach(),alpha_optimizer=alphaopt.state_dict(),controls=collected,updates=updates),OUT/'checkpoint.tmp');(OUT/'checkpoint.tmp').replace(OUT/'checkpoint.pt');lastreport=collected
 finally:
  for c in conns:
   try:c.send(('close',None))
   except (BrokenPipeError,EOFError):pass
  for p in procs:p.join(timeout=5)
 env=JointEnv(policy,None);rows=[]
 try:
  for task in range(3):
   for initial in range(50):
    video=JointVideo(OUT/f'rollout-task{task}-init{initial}.mp4',TEXTS[task]) if initial in [30,31,32] else None
    env.video=video;ob=env.reset(task,initial)
    while not env.done:
     with torch.no_grad():a,_,_,_=policy.act_signal(batch([ob]),None,True)
     ob,_,_,_=env.step(a[0].cpu().numpy())
    if video:video.close()
    env.video=None;row=dict(task=task,initial=initial,success=env.success,controls=env.t);rows.append(row);write(f'eval-task{task}-init{initial}.json',row)
 finally:env.close()
 write('result.json',dict(status='completed',episodes=150,successes=sum(r['success'] for r in rows),by_task={str(t):sum(r['success'] for r in rows if r['task']==t) for t in range(3)},reserved_initial_states_30_49={str(t):sum(r['success'] for r in rows if r['task']==t and r['initial']>=30) for t in range(3)},rows=rows))

if __name__=='__main__':
 result=dict(status='running',started_at=time.time())
 try:main();result.update(status='completed',exit_code=0)
 except BaseException:result.update(status='failed',exit_code=1,error=traceback.format_exc());traceback.print_exc()
 result['finished_at']=time.time();write('terminal.json',result);sys.exit(result['exit_code'])
