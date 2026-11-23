"""Goal-conditioned visual Gaussian policy over complete 7D control actions."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F

class ActionPolicy(nn.Module):
    def __init__(self,sft):
        super().__init__()
        self.encoder=copy.deepcopy(sft.encoder)
        for p in self.encoder.parameters():p.requires_grad_(True)
        self.goal=nn.Sequential(nn.Linear(1,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.proprio=nn.Sequential(nn.Linear(22,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.actor=nn.Sequential(nn.Linear(704,512),nn.Tanh(),nn.Linear(512,512),nn.Tanh(),nn.Linear(512,7))
        self.critic=nn.Sequential(nn.Linear(704,512),nn.Tanh(),nn.Linear(512,512),nn.Tanh(),nn.Linear(512,1))
        self.logstd=nn.Parameter(torch.tensor([.3,.3,.3,.1,.1,.1,.1]).log())
        self.register_buffer('state_mean',sft.state_mean.detach().clone())
        self.register_buffer('state_std',sft.state_std.detach().clone())

    def cache_features(self,rgb,eef,initial,goal,clock):
        b=rgb.shape[0]
        x=rgb.reshape(-1,3,128,128).float()/255.
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        vision=self.encoder((x-mean)/std).reshape(b,512)
        prop=torch.cat([((eef-self.state_mean)/self.state_std).reshape(b,14),
                        (initial-self.state_mean)/self.state_std,clock.reshape(b,1)],dim=-1)
        return torch.cat([vision,prop,goal.float().reshape(b,1)/20.],dim=-1)

    def from_cache(self,c):
        x=torch.cat([c[:,:512],self.proprio(c[:,512:534]),self.goal(c[:,534:])],dim=-1)
        mean=self.actor(x)
        return torch.distributions.Normal(mean,self.logstd.clamp(-4.,1.).exp()),self.critic(x).squeeze(-1)

    def forward(self,rgb,eef,initial,goal,clock):
        return self.from_cache(self.cache_features(rgb,eef,initial,goal,clock))

    @staticmethod
    def log_prob(dist,z):
        # Exact tanh change of variables for the actually executed action.
        return (dist.log_prob(z)-2.*(math.log(2.)-z-F.softplus(-2.*z))).sum(-1)

    def act(self,obs,deterministic=False):
        dist,value=self(*obs)
        z=dist.mean if deterministic else dist.sample()
        return z.tanh(),z,self.log_prob(dist,z),value
