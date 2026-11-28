"""Torch batch form of robosuite 1.4.1 fixed-impedance OSC_POSE."""
import torch

def rotation(delta):
 # Rodrigues with sinc handles exactly zero actions without a special branch.
 angle=torch.linalg.vector_norm(delta,dim=-1)
 x,y,z=delta.unbind(-1);o=torch.zeros_like(x)
 k=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(-1,3,3)
 eye=torch.eye(3,device=delta.device,dtype=delta.dtype)[None]
 return eye+torch.sinc(angle/torch.pi)[:,None,None]*k+(.5*torch.sinc(angle/(2*torch.pi)).square())[:,None,None]*(k@k)

def torque(mass,jac,pos,ori,velocity,qpos,qvel,initial,bias,goalpos,goalori,kp,kd):
 inv=torch.linalg.inv(mass);jt=jac.transpose(-1,-2)
 lam=torch.linalg.pinv(jac@inv@jt,rtol=1e-6)
 lp=torch.linalg.pinv(jac[:,:3]@inv@jt[:,:,:3],rtol=1e-6)
 lr=torch.linalg.pinv(jac[:,3:]@inv@jt[:,:,3:],rtol=1e-6)
 error=.5*torch.cross(ori.transpose(-1,-2),goalori.transpose(-1,-2),dim=-1).sum(-2)
 wrench=torch.cat([(lp@((goalpos-pos)*kp[:3]-velocity[:,:3]*kd[:3])[...,None]).squeeze(-1),
                   (lr@(error*kp[3:]-velocity[:,3:]*kd[3:])[...,None]).squeeze(-1)],-1)
 null=torch.eye(7,device=mass.device,dtype=mass.dtype)[None]-inv@jt@lam@jac
 nullforce=mass@(10*(initial-qpos)-2*(10**.5)*qvel)[...,None]
 return (jt@wrench[...,None]+null.transpose(-1,-2)@nullforce).squeeze(-1)+bias
