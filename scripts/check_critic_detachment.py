"""Verify identical forward passes and isolate critic-to-actor gradient coupling."""
from pathlib import Path
import json
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize,DummyVecEnv
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha
from rl_project.bc_initialize import tensor_hash
from rl_project.critic_detached_policy import CriticDetachedPolicy

torch.set_num_threads(2)
source=ROOT/'outputs/official_bc_shared_rl224_seed901'
norm=VecNormalize.load(source/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False
data=torch.load(ROOT/'outputs/vfe_shared_rl224_v1/demo_0.pt',weights_only=True,mmap=True)
obs={'state':data['state'][:64].numpy(),'agentview':data['pooled'][:64,0].numpy(),'wrist':data['pooled'][:64,1].numpy()}
obs={k:torch.as_tensor(v,device='cuda') for k,v in norm.normalize_obs(obs).items()}
base=PPO.load(source/'bc_model.zip',device='cuda')
candidate=PPO.load(source/'bc_model.zip',device='cuda',custom_objects={'policy_class':CriticDetachedPolicy})
assert tensor_hash(base.policy.state_dict())==tensor_hash(candidate.policy.state_dict())
with torch.no_grad():
    base_actions=base.policy.get_distribution(obs).distribution.mean.clone()
    actions=candidate.policy.get_distribution(obs).distribution.mean.clone()
    assert torch.equal(actions,base_actions)
    assert torch.equal(base.policy.predict_values(obs),candidate.policy.predict_values(obs))
measures={}
for name,model in [('shared',base),('detached',candidate)]:
    model.policy.optimizer.zero_grad(set_to_none=True)
    loss=(model.policy.predict_values(obs)-1.).square().mean();loss.backward()
    gradient=sum(float(p.grad.abs().sum()) for p in model.policy.features_extractor.parameters() if p.grad is not None)
    measures[name+'_critic_feature_gradient_l1']=gradient
    if name=='shared':assert gradient>0
    else:assert gradient==0
    model.policy.optimizer.step()
    with torch.no_grad():change=float((model.policy.get_distribution(obs).distribution.mean-actions).abs().max())
    measures[name+'_actor_change_after_critic_only_step']=change
assert measures['detached_actor_change_after_critic_only_step']==0
assert measures['shared_actor_change_after_critic_only_step']>0
candidate.policy.optimizer.zero_grad(set_to_none=True)
loss=-candidate.policy.get_distribution(obs).log_prob(torch.zeros(64,7,device='cuda')).mean();loss.backward()
actor_gradient=sum(float(p.grad.abs().sum()) for p in candidate.policy.features_extractor.parameters() if p.grad is not None)
assert actor_gradient>0
result=dict(passed=True,initial_parameters_identical=True,initial_actor_and_value_outputs_bitwise_equal=True,
    actor_feature_gradients_preserved=actor_gradient,**measures,source_sha256=sha(__file__),
    policy_sha256=sha(ROOT/'src/rl_project/critic_detached_policy.py'),
    limitation='Mechanistic gradient test only; not evidence of improved PPO learning')
out=ROOT/'outputs/critic_detachment_preflight';out.mkdir(parents=True,exist_ok=False)
(out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));norm.close()
