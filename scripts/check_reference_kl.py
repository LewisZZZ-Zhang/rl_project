"""Check reference loading RNG preservation, KL direction, and frozen reference gradients."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha
from rl_project.ppo_reference_kl import ReferenceKLPPO,gaussian_reference_kl
from rl_project.critic_detached_policy import CriticDetachedPolicy

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2);source=ROOT/'outputs/official_bc_shared_rl224_seed901'
    model=ReferenceKLPPO.load(source/'bc_model.zip',device='cuda',custom_objects={'policy_class':CriticDetachedPolicy})
    model.policy.set_training_mode(False)
    norm=VecNormalize.load(source/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    caches=[torch.load(ROOT/'outputs/completion_blind_training_v1/cache'/f'C{i:03d}.pt',weights_only=True) for i in range(4)]
    states=np.stack([c['state'].numpy() for c in caches]);pooled=np.stack([c['pooled'].numpy() for c in caches])
    observations={k:torch.from_numpy(value).to('cuda') for k,value in dict(state=norm.normalize_obs({'state':states})['state'],agentview=pooled[:,0],wrist=pooled[:,1]).items()}
    random.seed(1201);np.random.seed(1201);torch.manual_seed(1201);torch.cuda.manual_seed_all(1201)
    py=random.getstate();npy=np.random.get_state();cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    model.configure_reference(.1,source/'bc_model.zip',a.output/'reference_kl.jsonl')
    after=np.random.get_state()
    assert random.getstate()==py and np.array_equal(npy[1],after[1]) and npy[0]==after[0] and npy[2:]==after[2:]
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    reference=model._bc_stream.reference
    initial=gaussian_reference_kl(model.policy,reference,observations);assert abs(float(initial.detach()))<1e-7
    with torch.no_grad():model.policy.action_net.bias[0].add_(.05)
    before=gaussian_reference_kl(model.policy,reference,observations)
    optimizer=torch.optim.SGD([model.policy.action_net.bias],lr=1e-4);model.policy.zero_grad(set_to_none=True)
    before.backward();optimizer.step()
    after=gaussian_reference_kl(model.policy,reference,observations)
    assert float(after.detach())<float(before.detach()) and float(before.detach())>0
    assert all(p.grad is None and not p.requires_grad for p in reference.parameters())
    frozen=model.close_reference();assert frozen['reference_unchanged'] and frozen['reference_gradients_absent']
    norm.close()
    result=dict(passed=True,engineering_only=True,reference_checkpoint_sha256=sha(source/'bc_model.zip'),source_sha256=sha(__file__),
        all_rng_streams_preserved=True,identity_kl=float(initial.detach()),perturbed_kl_before=float(before.detach()),
        perturbed_kl_after_bias_only_step=float(after.detach()),reference_frozen=True,
        caveat='Mechanistic direction/RNG check only, not proof of PPO learning improvement')
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
