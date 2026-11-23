"""Contract tests for direct-action PPO; no simulator rollout or research score."""
import torch
from action_model import ActionPolicy
from dp_model import VisualDiffusionPolicy

torch.manual_seed(42);torch.set_num_threads(2)
sft=VisualDiffusionPolicy().eval()
for p in sft.parameters():p.requires_grad_(False)
policy=ActionPolicy(sft)
rgb=torch.randint(0,256,(2,2,2,3,128,128),dtype=torch.uint8)
obs=(rgb,torch.zeros(2,2,7),torch.zeros(2,7),torch.tensor([5.,20.]),torch.tensor([.02,.02]))
with torch.no_grad():action,z,oldlog,_=policy.act(obs)
assert action.shape==(2,7) and action.abs().max()<=1 and torch.isfinite(action).all()
dist,value=policy(*obs);newlog=policy.log_prob(dist,z)
assert torch.allclose(newlog,oldlog,atol=1e-5,rtol=1e-5)
assert torch.allclose((newlog-oldlog).exp(),torch.ones(2),atol=1e-5)
assert torch.isfinite(policy.log_prob(dist,torch.full_like(z,1000.))).all()
loss=-newlog.mean()+.5*(value-.5).square().mean()
loss.backward()
for module in [policy.encoder,policy.actor,policy.critic,policy.goal,policy.proprio]:
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in module.parameters())
assert all(p.grad is None for p in sft.parameters())
before=next(policy.encoder.parameters()).detach().clone()
frozen=next(sft.encoder.parameters()).detach().clone()
optimizer=torch.optim.Adam(policy.parameters(),lr=1e-4);optimizer.step()
assert not torch.equal(before,next(policy.encoder.parameters()))
assert torch.equal(frozen,next(sft.encoder.parameters()))
assert next(policy.encoder.parameters()).data_ptr()!=next(sft.encoder.parameters()).data_ptr()
print('PASS: seven-dimensional bounded actions, matching PPO likelihood, finite tanh Jacobian, trainable vision/goal/actor/critic, frozen independent SFT')
