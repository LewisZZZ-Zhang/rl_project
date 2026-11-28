"""Two-rollout engineering probe of observations, updates and CUDA determinism."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

if '--deterministic' in sys.argv:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.report_native_env import task_spec
from run_report_ppo import make_encoder, make_environment, sha, write


def array_sha(value):
    """Hash numerical contents rather than nondeterministic archive metadata."""
    value = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


def state_sha(policy):
    """Hash all named policy tensors in stable name order."""
    return {k:array_sha(v.detach().cpu().numpy()) for k,v in sorted(policy.state_dict().items())}


class ReproProbe(PPO):
    """Run unchanged SB3 updates while recording first-divergence evidence."""

    def train(self):
        """Snapshot rollout contents, random states and post-update parameters."""
        buffer = self.rollout_buffer
        folder = self.probe_output/f'step{self.num_timesteps}'
        folder.mkdir()
        fields = {name:getattr(buffer,name) for name in
                  ('actions','rewards','values','log_probs','advantages','returns','episode_starts')}
        fields['state'] = buffer.observations['state']
        np.savez_compressed(folder/'rollout.npz',**fields)
        before = dict(policy=state_sha(self.policy),rollout={k:array_sha(v) for k,v in fields.items()},
                      observation={k:array_sha(v) for k,v in buffer.observations.items()},
                      torch_rng=array_sha(torch.get_rng_state().numpy()),
                      cuda_rng=[array_sha(s.cpu().numpy()) for s in torch.cuda.get_rng_state_all()],
                      numpy_rng=hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest())
        super().train()
        np.savez_compressed(folder/'policy.npz',**{k:v.detach().cpu().numpy() for k,v in self.policy.state_dict().items()})
        write(folder/'comparison_fields.json',dict(before=before,after_policy=state_sha(self.policy),
              steps=self.num_timesteps,completed_epochs=self._n_updates))


def main():
    """Test real on-policy updates without scoring short rollouts as evaluations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deterministic',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(args.deterministic)
    protocol = json.loads((args.run/'protocol.json').read_text())
    assert protocol['initialization']=='bc' and protocol['freeze_state_normalization']
    encoder = make_encoder('cuda')
    instruction = task_spec(protocol['task'])['instruction']
    encoder.encode_instruction(instruction)
    raw = SubprocVecEnv([partial(make_environment,protocol['task'],protocol['horizon'])
                        for _ in range(protocol['n_envs'])],start_method='spawn')
    norm = VecNormalize.load(args.run/'initial_normalization.pkl',raw)
    norm.training = False
    env = MultimodalVecObservations(norm,encoder,[instruction]*protocol['n_envs'])
    source = {n:sha(args.run/n) for n in ['initial_model.zip','initial_normalization.pkl']}
    try:
        model = ReproProbe.load(args.run/'initial_model.zip',env=env,device='cuda')
        assert model.num_timesteps==0 and model._n_updates==0 and not model.policy.optimizer.state
        model.probe_output = args.output
        initial = state_sha(model.policy)
        rms = norm.obs_rms['state']
        initial_rms = (rms.count,rms.mean.copy(),rms.var.copy())
        budget = 2*model.n_steps*env.num_envs
        model.learn(budget)
        assert model.num_timesteps==budget and model.policy.optimizer.state and model._n_updates>0
        assert rms.count==initial_rms[0] and np.array_equal(rms.mean,initial_rms[1]) and np.array_equal(rms.var,initial_rms[2])
        assert all(sha(args.run/n)==h for n,h in source.items())
        encoder.assert_frozen()
        write(args.output/'result.json',dict(complete=True,engineering_only=True,experiment_success_rate=None,
              source=str(args.run),source_sha256=source,script_sha256=sha(Path(__file__)),
              transitions=budget,initial_policy=initial,final_policy=state_sha(model.policy),
              deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
              cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              state_normalizer_unchanged=True,source_files_unchanged=True))
    except BaseException as exc:
        write(args.output/'error.json',dict(error=repr(exc)))
        raise
    finally:
        env.close()


if __name__=='__main__':
    main()
