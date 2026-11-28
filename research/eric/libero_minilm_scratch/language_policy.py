"""Text-conditioned full-action policy. No scalar-goal input to Actor/Critic."""
import torch
from torch import nn
from pathlib import Path
from transformers import AutoTokenizer,AutoModel
import torch.nn.functional as F
from action_model import ActionPolicy

WORDS={5.:'five',7.5:'seven point five',10.:'ten',15.:'fifteen',20.:'twenty',6.:'six',12.:'twelve'}
def instruction(goal,variant=0):
    value=WORDS.get(float(goal),f'{float(goal):g}') if variant%2 else f'{float(goal):g}'
    templates=['Push the block {} centimeters forward.','Move the block forward by {} centimeters.','Slide the block {} centimeters ahead.']
    return templates[(variant//2)%3].format(value)

class LanguageActionPolicy(ActionPolicy):
    def __init__(self,sft,bc_state=None):
        super().__init__(sft)
        if bc_state is not None:raise ValueError("Scratch run forbids prior policy checkpoints")
        del self.goal
        assets=Path(__file__).resolve().parent.parent/'assets/text_encoder'
        self.tokenizer=AutoTokenizer.from_pretrained(str(assets),local_files_only=True)
        self.text_encoder=AutoModel.from_pretrained(str(assets),local_files_only=True).eval()
        for p in self.text_encoder.parameters():p.requires_grad_(False)
        self.text_projection=nn.Sequential(nn.Linear(384,256),nn.LayerNorm(256))
        self._raw_text_cache={}
        for name in ('actor','critic'):
            old=getattr(self,name)[0];new=nn.Linear(896,512)
            with torch.no_grad():
                new.weight[:,:640].copy_(old.weight[:,:640]);new.bias.copy_(old.bias)
            getattr(self,name)[0]=new
        self._text_cache={};self.text_frozen=False
        for p in self.encoder.parameters():p.requires_grad_(True)
    def encode_text(self,texts):
        if isinstance(texts,str) or not all(isinstance(t,str) and t for t in texts):raise TypeError('Expected nonempty text strings')
        device=self.text_projection[0].weight.device
        missing=list(dict.fromkeys(t for t in texts if t not in self._raw_text_cache))
        if missing:
            self.text_encoder.eval()
            tokens=self.tokenizer(missing,padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
            with torch.no_grad():
                h=self.text_encoder(**tokens).last_hidden_state;m=tokens['attention_mask'].unsqueeze(-1).to(h.dtype)
                vectors=F.normalize((h*m).sum(1)/m.sum(1).clamp_min(1),p=2,dim=-1)
            self._raw_text_cache.update({t:v.detach() for t,v in zip(missing,vectors)})
        return self.text_projection(torch.stack([self._raw_text_cache[t] for t in texts]))
    def freeze_text(self):
        self.text_encoder.eval();self.text_projection.eval()
        for module in (self.text_encoder,self.text_projection):
            for p in module.parameters():p.requires_grad_(False)
        self.text_frozen=True;self._text_cache.clear()
    def cached_text(self,texts):
        if not self.text_frozen:return self.encode_text(texts)
        for t in set(texts):
            if t not in self._text_cache:
                with torch.no_grad():self._text_cache[t]=self.encode_text([t])[0].detach()
        return torch.stack([self._text_cache[t] for t in texts])
    def cache_features(self,rgb,eef,initial,texts,clock):
        # Reuse visual/proprio processing; discard its dummy scalar column.
        c=super().cache_features(rgb,eef,initial,torch.zeros(len(rgb),device=rgb.device),clock)
        return torch.cat([c[:,:534],self.cached_text(texts)],-1)
    def from_cache_signal(self,c,unused_signal=None):
        if c.shape[-1]!=790:raise ValueError('Expected visual512 + state22 + text256')
        x=torch.cat([c[:,:512],self.proprio(c[:,512:534]),c[:,534:]],-1)
        return torch.distributions.Normal(self.actor(x),self.logstd.clamp(-4,1).exp()),self.critic(x.detach()).squeeze(-1)
    def with_signal(self,obs,unused_signal=None):return self.from_cache_signal(self.cache_features(*obs))
    def act_signal(self,obs,unused_signal=None,deterministic=False):
        dist,value=self.with_signal(obs);z=dist.mean if deterministic else dist.sample()
        return z.tanh(),z,self.log_prob(dist,z),value
