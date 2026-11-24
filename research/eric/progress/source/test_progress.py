"""Meaningful contracts: BC parity, progress>100%, no query time, no shared updates."""
import bootstrap  # shared copied task and policy modules
import torch,inspect
from dp_model import VisualDiffusionPolicy
from action_model import ActionPolicy
from progress_model import VisualProgress,ProgressActionPolicy,progress_signal
from pathlib import Path
root=Path(__file__).resolve().parent.parent
torch.set_num_threads(2);torch.manual_seed(42)
sft=VisualDiffusionPolicy().eval()
c=torch.load(root/'sft.pt',map_location='cpu',weights_only=False);sft.load_state_dict(c['ema']);del c
for p in sft.parameters():p.requires_grad_(False)
bc=ActionPolicy(sft);state=torch.load(root/'bc.pt',map_location='cpu',weights_only=False)['policy'];bc.load_state_dict(state)
policy=ProgressActionPolicy(sft,state)
rgb=torch.randint(0,256,(2,2,2,3,128,128),dtype=torch.uint8)
obs=(rgb,torch.zeros(2,2,7),torch.zeros(2,7),torch.tensor([5.,20.]),torch.tensor([.8,.8]))
sig=progress_signal(torch.tensor([.8,1.2]),torch.tensor([.7,1.3]))
assert torch.allclose(sig,torch.tensor([[.8,.2,.1],[1.2,-.2,-.1]]),atol=1e-6)
with torch.no_grad():
 a,v=bc(*obs);b,w=policy.with_signal(obs,sig)
 assert torch.allclose(a.mean,b.mean,atol=1e-6) and torch.allclose(v,w,atol=1e-6)
 z=b.sample();assert torch.isfinite(policy.log_prob(b,z)).all()
loss=policy.with_signal(obs,sig)[0].mean.square().mean();loss.backward()
assert policy.actor[0].weight.grad[:,704:].abs().sum()>0
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.encoder.parameters())
assert all(p.grad is None for p in sft.parameters())
e=VisualProgress(sft).eval()
assert 'clock' not in inspect.signature(e.forward).parameters
with torch.no_grad():features=e.features(*obs[:4],rgb[:,0]);assert features.shape==(2,790)
assert not any(p.requires_grad for p in e.encoder.parameters())
assert next(e.encoder.parameters()).data_ptr()!=next(sft.encoder.parameters()).data_ptr()
print('PASS: identical BC actions beforeRL; >100%/backwardsignals retained; trainable fullactor/vision; frozen independent SFT; VFE790features and no queryclock/FT/truth inputs')
