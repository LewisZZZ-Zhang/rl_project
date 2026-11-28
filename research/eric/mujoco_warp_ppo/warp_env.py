"""Normal-start visual observations and independent episode resets on GPU."""
from warp_control import *
TEXTS=['close the top drawer of the cabinet','close the microwave','open the top drawer of the cabinet']
class WarpEnv(WarpControl):
 def __init__(self,task,n=128):
  super().__init__(task,n);self.bank={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in np.load(B/f'assets/resets{task}.npz').items()}
  self.eefbody=mujoco.mj_name2id(self.cpu,mujoco.mjtObj.mjOBJ_BODY,self.meta['eef_body']);self.t=torch.zeros(n,device='cuda',dtype=torch.long)
  self.states=torch.zeros(n,2,7,device='cuda');self.initial=torch.tensor(self.meta['initial_joint'],device='cuda')[None].expand(n,-1)
  self.initial_state=torch.zeros(n,7,device='cuda');self.frames=torch.zeros(n,2,2,3,128,128,device='cuda',dtype=torch.uint8)
  self.reset(torch.arange(n,device='cuda'))
 def state(self):
  q=wp.to_torch(self.d.xquat)[:,self.eefbody];w=q[:,0].clamp(-1,1);den=(1-w*w).clamp_min(0).sqrt();angle=2*torch.acos(w);axis=q[:,1:]*torch.where(den>1e-8,angle/den.clamp_min(1e-8),torch.zeros_like(den))[:,None]
  gr=wp.to_torch(self.d.qpos)[:,self.meta['gripper_qpos']];return torch.cat([self.position(),axis,(gr[:,0:1]-gr[:,1:2])*.5],-1)
 def images(self):return self.render().permute(0,1,4,2,3).contiguous()
 def reset(self,ids,initial_ids=None):
  if ids.numel()==0:return
  chosen=torch.randint(30,(len(ids),),device='cuda') if initial_ids is None else initial_ids
  for name in ['qpos','qvel','ctrl']:wp.to_torch(getattr(self.d,name))[ids]=self.bank[name][chosen]
  wp.to_torch(self.d.qacc_warmstart)[ids]=0;wp.to_torch(self.d.time)[ids]=0
  self.grip[ids]=self.bank['grip'][chosen];self.t[ids]=0;mjw.forward(self.m,self.d);self.goalori[ids]=self.orientation()[ids]
  s=self.state();im=self.images();self.states[ids]=s[ids,None].expand(-1,2,-1);self.frames[ids]=im[ids,None].expand(-1,2,-1,-1,-1,-1);self.initial_state[ids]=s[ids]
 def observe(self):return self.frames,self.states,self.initial_state,[TEXTS[self.task]]*self.n,self.t.float()/400
 def control(self,action):
  super().step(action);self.t+=1;self.states[:,0]=self.states[:,1].clone();self.states[:,1]=self.state();self.frames[:,0]=self.frames[:,1].clone();self.frames[:,1]=self.images()
  q=wp.to_torch(self.d.qpos)[:,self.meta['goal_qpos']];success=(q>0) if self.task==0 else ((q>-.005) if self.task==1 else (q<-.14));done=success|(self.t>=400)
  return success.float(),done
