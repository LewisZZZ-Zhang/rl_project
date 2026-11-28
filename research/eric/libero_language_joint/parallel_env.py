"""CPU MuJoCo workers; one parent owns batched CUDA inference."""
import multiprocessing as mp
import traceback
import numpy as np

def worker(conn,rank):
 from joint_common import JointEnv
 import torch
 torch.set_num_threads(1)
 env=JointEnv(None,None);env.prefix=0;env.rng=np.random.default_rng(4200+rank)
 try:
  while True:
   cmd,arg=conn.recv()
   if cmd=='close':break
   if cmd=='reset':
    ob=env.reset(task=rank%3);conn.send((True,(ob,env.done)))
   else:
    action,phase=arg;reward=env.execute(action,phase);conn.send((True,(env.obs(),reward,env.done)))
 except BaseException:conn.send((False,traceback.format_exc()))
 finally:env.close();conn.close()

class ParallelEnv:
 def __init__(self,policy,teacher,n=12):
  from joint_common import torch,D
  self.policy=policy;self.teacher=teacher;self.prefix=0;self.n=n;self.obs=[None]*n
  self.ctx=mp.get_context('spawn');self.conns=[];self.processes=[]
  self.generator=torch.Generator(device=D).manual_seed(4277)
  for rank in range(n):
   a,b=self.ctx.Pipe();p=self.ctx.Process(target=worker,args=(b,rank),daemon=True);p.start();b.close();self.conns.append(a);self.processes.append(p)
 def recv(self,i):
  ok,payload=self.conns[i].recv()
  if not ok:raise RuntimeError(payload)
  return payload
 def batch(self,ids):
  from joint_common import torch,D
  return tuple(list(z) if k==3 else torch.as_tensor(np.stack(z),device=D) for k,z in enumerate(zip(*(self.obs[i] for i in ids))))
 def reset(self,ids):
  from joint_common import torch
  pending=list(ids)
  while pending:
   for i in pending:self.conns[i].send(('reset',None))
   restart=[]
   for i in pending:
    self.obs[i],done=self.recv(i)
    if done:restart.append(i)
   active=[i for i in pending if i not in restart]
   for t in range(0,self.prefix,4):
    if not active:break
    with torch.no_grad():
     f=self.policy.cache_features(*self.batch(active));c=torch.cat([f[:,:533],f[:,534:]],-1);a=self.teacher.act(c,self.generator)[:,:min(4,self.prefix-t)].cpu().numpy()
    for j in range(a.shape[1]):
     for k,i in enumerate(active):self.conns[i].send(('step',(a[k,j],'sft')))
     live=[];keep=[]
     for k,i in enumerate(active):
      self.obs[i],_,done=self.recv(i)
      if done:restart.append(i)
      else:live.append(i);keep.append(k)
     active=live;a=a[keep]
     if not active:break
   pending=restart
 def step(self,ids,actions):
  for i,a in zip(ids,actions):self.conns[i].send(('step',(a,'rl')))
  rewards=[];dones=[]
  for i in ids:
   self.obs[i],r,d=self.recv(i);rewards.append(r);dones.append(d)
  self.reset([i for i,d in zip(ids,dones) if d])
  return rewards,dones
 def close(self):
  for c in self.conns:c.send(('close',None))
  for p in self.processes:p.join(timeout=10)
