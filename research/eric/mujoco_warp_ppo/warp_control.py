"""GPU batched OSC actuator bridge for the exported LIBERO model."""
import os,sys,json
from pathlib import Path
B=Path(os.environ['WARP_WORKSPACE']);sys.path.insert(0,str(B/'dependencies'))
import numpy as np
import mujoco,warp as wp,mujoco_warp as mjw,torch
from batched_osc import rotation,torque

class WarpControl:
 def __init__(self,task,n=128):
  wp.init();wp.set_device('cuda:0');self.task=task;self.n=n
  self.cpu=mujoco.MjModel.from_xml_path(str(B/f'assets/task{task}.xml'));self.meta=json.loads((B/f'assets/controller{task}.json').read_text());c=self.cpu
  initial=np.load(B/f'assets/task{task}.npz');d=mujoco.MjData(c);d.qpos[:]=initial['qpos'];d.qvel[:]=initial['qvel'];d.ctrl[:]=initial['ctrl'];mujoco.mj_forward(c,d)
  self.m=mjw.put_model(c);self.d=mjw.put_data(c,d,nworld=n,nconmax=128,njmax=1024)
  self.site=mujoco.mj_name2id(c,mujoco.mjtObj.mjOBJ_SITE,self.meta['eef_name']);body=int(c.site_bodyid[self.site]);self.body=wp.array(np.full(n,body,np.int32),dtype=int)
  self.jp=wp.zeros((n,3,c.nv),dtype=float);self.jr=wp.zeros((n,3,c.nv),dtype=float)
  self.iv=torch.tensor(self.meta['qvel_index'],device='cuda');self.iq=torch.tensor(self.meta['qpos_index'],device='cuda');self.ia=torch.tensor(self.meta['arm_actuators'],device='cuda');self.ig=torch.tensor(self.meta['gripper_actuators'],device='cuda')
  self.kp=torch.tensor(self.meta['kp'],device='cuda');self.kd=torch.tensor(self.meta['kd'],device='cuda');self.scale=torch.tensor(self.meta['scale_max'],device='cuda');self.initial=torch.tensor(self.meta['initial_joint'],device='cuda')[None].expand(n,-1)
  rows=np.repeat(np.arange(c.nv),self.m.M_rownnz.numpy());self.rows=torch.tensor(rows,device='cuda');self.cols=torch.tensor(self.m.M_colind.numpy(),device='cuda',dtype=torch.long)
  self.ctrlrange=torch.tensor(c.actuator_ctrlrange,device='cuda',dtype=torch.float32)
  # Ten normal reset controls have opened both fingers to their saturation values.
  self.grip=torch.tensor([1.,-1.],device='cuda')[None].repeat(n,1)
  mjw.forward(self.m,self.d);self.goalori=self.orientation().clone()
  cams=[mujoco.mj_id2name(c,mujoco.mjtObj.mjOBJ_CAMERA,i) in ['agentview','robot0_eye_in_hand'] for i in range(c.ncam)]
  self.rc=mjw.create_render_context(c,nworld=n,cam_res=(128,128),cam_active=cams,render_rgb=True,use_textures=True,enabled_geom_groups=[1])
 def position(self):return wp.to_torch(self.d.site_xpos)[:,self.site]
 def orientation(self):return wp.to_torch(self.d.site_xmat)[:,self.site]
 def step(self,actions):
  actions=actions.clamp(-1,1);delta=actions[:,:6]*self.scale;goalpos=self.position().clone()+delta[:,:3]
  proposed=rotation(delta[:,3:])@self.orientation();moving=(delta[:,3:]!=0).any(-1)
  self.goalori=torch.where(moving[:,None,None],proposed,self.goalori)
  for _ in range(round(.05/self.cpu.opt.timestep)):
   mjw.forward(self.m,self.d)
   point=wp.from_torch(self.position().contiguous(),dtype=wp.vec3);mjw.jac(self.m,self.d,self.jp,self.jr,point,self.body)
   jac=torch.cat([wp.to_torch(self.jp),wp.to_torch(self.jr)],dim=1)[:,:,self.iv]
   full=torch.zeros((self.n,self.cpu.nv,self.cpu.nv),device='cuda');full[:,self.rows,self.cols]=wp.to_torch(self.d.M);full[:,self.cols,self.rows]=wp.to_torch(self.d.M)
   mass=full[:,self.iv][:,:,self.iv];qv=wp.to_torch(self.d.qvel)[:,self.iv];qp=wp.to_torch(self.d.qpos)[:,self.iq];bias=wp.to_torch(self.d.qfrc_bias)[:,self.iv]
   force=torque(mass,jac,self.position(),self.orientation(),(jac@qv[...,None]).squeeze(-1),qp,qv,self.initial,bias,goalpos,self.goalori,self.kp,self.kd)
   ctrl=wp.to_torch(self.d.ctrl);limits=self.ctrlrange[self.ia];ctrl[:,self.ia]=force.clamp(limits[:,0],limits[:,1])
   self.grip=(self.grip+torch.tensor([-.01,.01],device='cuda')*actions[:,6:].sign()).clamp(-1,1)
   limits=self.ctrlrange[self.ig];ctrl[:,self.ig]=limits.mean(-1)+.5*(limits[:,1]-limits[:,0])*self.grip
   mjw.step(self.m,self.d)
  mjw.forward(self.m,self.d)
 def render(self):
  mjw.refit_bvh(self.m,self.d,self.rc);mjw.render(self.m,self.d,self.rc)
  p=wp.to_torch(self.rc.rgb_data).to(torch.int64)
  return torch.stack([(p>>16)&255,(p>>8)&255,p&255],-1).to(torch.uint8).reshape(self.n,2,128,128,3)
