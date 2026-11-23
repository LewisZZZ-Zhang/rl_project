"""Goal-conditioned visual Diffusion Policy; force/wrench excluded by contract."""
import torch
from torch import nn
from torchvision.models import resnet18
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

def groupnorm(module):
    for name,child in module.named_children():
        if isinstance(child,nn.BatchNorm2d):
            setattr(module,name,nn.GroupNorm(8,child.num_features))
        else:groupnorm(child)
    return module

class VisualDiffusionPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=groupnorm(resnet18(weights=None))
        self.encoder.fc=nn.Linear(512,128)
        self.unet=ConditionalUnet1D(input_dim=7,global_cond_dim=534,
            diffusion_step_embed_dim=128,down_dims=[256,512,1024],kernel_size=5,n_groups=8,cond_predict_scale=True)
        self.noise=DDPMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',
                                 clip_sample=True,prediction_type='epsilon')
        self.register_buffer('state_mean',torch.zeros(7))
        self.register_buffer('state_std',torch.ones(7))
        self.register_buffer('action_mean',torch.zeros(7))
        self.register_buffer('action_std',torch.ones(7))

    def condition(self,images,state,initial,goal):
        # B, observation history=2, cameras=2, RGB=3, H,W.
        b=images.shape[0]
        im=images.reshape(-1,3,128,128).float()/255.
        mean=im.new_tensor([.485,.456,.406])[None,:,None,None]
        std=im.new_tensor([.229,.224,.225])[None,:,None,None]
        vision=self.encoder((im-mean)/std).reshape(b,-1)
        return torch.cat([vision,((state-self.state_mean)/self.state_std).reshape(b,-1),
                          (initial-self.state_mean)/self.state_std,goal.float().reshape(b,1)/20.],dim=-1)

    def loss(self,images,state,initial,goal,actions,mask):
        actions=(actions-self.action_mean)/self.action_std
        eps=torch.randn_like(actions)
        t=torch.randint(100,(actions.shape[0],),device=actions.device)
        noisy=self.noise.add_noise(actions,eps,t)
        pred=self.unet(noisy,t,global_cond=self.condition(images,state,initial,goal))
        return ((pred-eps).square()*mask[:,:,None]).sum()/(mask.sum()*7).clamp_min(1)

    @torch.no_grad()
    def act(self,images,state,initial,goal,generator):
        scheduler=DDIMScheduler.from_config(self.noise.config)
        scheduler.set_timesteps(16,device=images.device)
        cond=self.condition(images,state,initial,goal)
        x=torch.randn((len(images),16,7),device=images.device,generator=generator)
        for t in scheduler.timesteps:
            pred=self.unet(x,t,global_cond=cond)
            x=scheduler.step(pred,t,x,eta=0.).prev_sample
        return x*self.action_std+self.action_mean
