"""Task-specific visual progress estimator, inspired by IC-VFE (not a reproduction).
No wall time, object truth, FT, teacher actions, or query future is an input.
"""
import bootstrap  # shared copied task and policy modules
import copy
import torch
from torch import nn
from action_model import ActionPolicy

class VisualProgress(nn.Module):
    def __init__(self,sft):
        super().__init__()
        self.encoder=copy.deepcopy(sft.encoder).eval()
        for p in self.encoder.parameters():p.requires_grad_(False)
        self.register_buffer('state_mean',sft.state_mean.clone())
        self.register_buffer('state_std',sft.state_std.clone())
        self.head=nn.Sequential(nn.Linear(790,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,1))
    @torch.no_grad()
    def features(self,rgb,eef,initial,goal,initial_rgb):
        b=len(rgb)
        images=torch.cat([rgb.reshape(b,4,3,128,128),initial_rgb.reshape(b,2,3,128,128)],dim=1)
        x=images.reshape(-1,3,128,128).float()/255
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        vision=self.encoder((x-mean)/std).reshape(b,768)
        prop=torch.cat([((eef-self.state_mean)/self.state_std).reshape(b,14),
                        (initial-self.state_mean)/self.state_std],dim=-1)
        return torch.cat([vision,prop,goal.float().reshape(b,1)/20],dim=-1)
    def forward(self,rgb,eef,initial,goal,initial_rgb):
        # Unbounded distance/20cm output preserves overshoot and backward motion.
        return self.head(self.features(rgb,eef,initial,goal,initial_rgb)).squeeze(-1)

class ProgressActionPolicy(ActionPolicy):
    def __init__(self,sft,bc_state):
        super().__init__(sft);self.load_state_dict(bc_state)
        for name in ['actor','critic']:
            module=getattr(self,name);old=module[0];new=nn.Linear(707,512)
            with torch.no_grad():
                new.weight.zero_();new.weight[:,:704].copy_(old.weight);new.bias.copy_(old.bias)
            module[0]=new
    def with_signal(self,obs,signal):
        c=self.cache_features(*obs)
        x=torch.cat([c[:,:512],self.proprio(c[:,512:534]),self.goal(c[:,534:]),signal],dim=-1)
        return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-4,1).exp()),self.critic(x).squeeze(-1)
    def act_signal(self,obs,signal,deterministic=False):
        dist,value=self.with_signal(obs,signal);z=dist.mean if deterministic else dist.sample()
        return z.tanh(),z,self.log_prob(dist,z),value

def progress_signal(progress,previous_progress):
    # Remaining fraction and change per control tick. Retain values above1.
    return torch.stack([progress,1-progress,progress-previous_progress],dim=-1).clamp(-5,5)
