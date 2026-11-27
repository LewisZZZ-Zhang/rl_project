import torch
from torch import nn
from action_model import ActionPolicy
from language_policy import LanguageActionPolicy,instruction
class Stub(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(3,128));self.register_buffer('state_mean',torch.zeros(7));self.register_buffer('state_std',torch.ones(7))
torch.set_num_threads(2);torch.manual_seed(42)
s=Stub();p=LanguageActionPolicy(s,ActionPolicy(s).state_dict())
assert not hasattr(p,'goal')
text=[instruction(5,1),instruction(15,1)]
f=torch.cat([torch.zeros(2,534),p.encode_text(text)],-1)
d,v=p.from_cache_signal(f)
assert d.mean.shape==(2,7) and v.shape==(2,)
assert not torch.allclose(d.mean[0],d.mean[1])
d.mean.sum().backward();assert p.text_encoder.weight_ih_l0.grad.abs().sum()>0
p.zero_grad();p.from_cache_signal(f.detach())[1].sum().backward();assert p.text_encoder.weight_ih_l0.grad is None
p.freeze_text();assert torch.allclose(p.cached_text(text),p.encode_text(text),atol=1e-5,rtol=1e-5)
try:p.encode_text([5.])
except TypeError:pass
else:raise AssertionError('numeric policy instruction accepted')
print('PASS: text changes action, actor gradient reaches text encoder, critic isolated, cached text matches, scalar rejected')
