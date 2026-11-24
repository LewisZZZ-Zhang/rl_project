import bootstrap
import torch
from torch import nn
from action_model import ActionPolicy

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
        return self.from_cache_signal(c,signal)
    def from_cache_signal(self,c,signal):
        x=torch.cat([c[:,:512],self.proprio(c[:,512:534]),self.goal(c[:,534:]),signal],dim=-1)
        return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-4,1).exp()),self.critic(x.detach()).squeeze(-1)
    def act_signal(self,obs,signal,deterministic=False):
        dist,value=self.with_signal(obs,signal);z=dist.mean if deterministic else dist.sample()
        return z.tanh(),z,self.log_prob(dist,z),value

def progress_signal(progress,previous_progress):
    # Remaining fraction and change per control tick. Retain values above1.
    return torch.stack([progress,1-progress,progress-previous_progress],dim=-1).clamp(-5,5)
