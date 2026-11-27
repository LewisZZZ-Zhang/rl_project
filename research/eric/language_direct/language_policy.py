"""Text-conditioned full-action policy. No scalar-goal input to Actor/Critic."""
import torch
from torch import nn
from action_model import ActionPolicy

WORDS={5.:'five',7.5:'seven point five',10.:'ten',15.:'fifteen',20.:'twenty',6.:'six',12.:'twelve'}
def instruction(goal,variant=0):
    value=WORDS.get(float(goal),f'{float(goal):g}') if variant%2 else f'{float(goal):g}'
    templates=['Push the block {} centimeters forward.','Move the block forward by {} centimeters.','Slide the block {} centimeters ahead.']
    return templates[(variant//2)%3].format(value)

class LanguageActionPolicy(ActionPolicy):
    def __init__(self,sft,bc_state):
        super().__init__(sft)
        self.load_state_dict(bc_state)
        del self.goal
        self.text_embedding=nn.Embedding(257,128,padding_idx=0)
        self.text_encoder=nn.GRU(128,256,batch_first=True)
        self.text_norm=nn.LayerNorm(256)
        for name in ('actor','critic'):
            old=getattr(self,name)[0];new=nn.Linear(896,512)
            with torch.no_grad():
                new.weight[:,:640].copy_(old.weight[:,:640]);new.bias.copy_(old.bias)
            getattr(self,name)[0]=new
        self._text_cache={};self.text_frozen=False
        for p in self.encoder.parameters():p.requires_grad_(False)
    def encode_text(self,texts):
        if isinstance(texts,str) or not all(isinstance(t,str) and t for t in texts):
            raise TypeError('Expected a batch of nonempty text instructions')
        device=self.text_embedding.weight.device
        encoded=[list(t.encode('utf-8')) for t in texts]
        if any(len(t)>128 for t in encoded):raise ValueError('Instruction exceeds 128 bytes')
        length=torch.tensor([len(t) for t in encoded],device=device)
        ids=torch.zeros((len(texts),int(length.max())),device=device,dtype=torch.long)
        for i,t in enumerate(encoded):ids[i,:len(t)]=torch.tensor(t,device=device)+1
        seq,_=self.text_encoder(self.text_embedding(ids))
        return self.text_norm(seq[torch.arange(len(texts),device=device),length-1])
    def freeze_text(self):
        for module in (self.text_embedding,self.text_encoder,self.text_norm):
            module.eval()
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
