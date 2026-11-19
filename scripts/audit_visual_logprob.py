"""Check frozen visual policy log probabilities across inference/update batch sizes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint


def main():
    """Use fixed validation observations without updating model or normalization."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--disable-tf32', action='store_true', help='Numerical diagnosis only; do not change research runs')
    a = p.parse_args()
    if a.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((a.run / 'manifest.json').read_text())
    config = manifest['config']
    assert config['fingerprint'] == fingerprint()
    assert config['observation_mode'] == 'proprio8_rgb'
    assert json.loads((a.run / 'complete.json').read_text())['timesteps'] == config['steps']
    torch.set_num_threads(1)
    raw = LadderEnv(config['task'], 'validation', config['horizon'], vision=True)
    norm = VecNormalize.load(a.run / 'final_vecnormalize.pkl', DummyVecEnv([lambda: raw]))
    norm.training, norm.norm_reward = False, False
    model = PPO.load(a.run / 'final_model.zip', device='cuda')
    try:
        obs, _ = raw.reset(seed=10000, options={'initial_state_id': 30})
        observations = []
        random = np.random.RandomState(997)
        for _ in range(256):
            observations.append(norm.normalize_obs({k: v[None].copy() for k, v in obs.items()}))
            obs, _, terminal, timeout, _ = raw.step(random.uniform(-1, 1, 7).astype(np.float32))
            if terminal or timeout:
                obs, _ = raw.reset(seed=10000, options={'initial_state_id': 30})
        batch = {k: np.concatenate([x[k] for x in observations]) for k in observations[0]}
        tensors, _ = model.policy.obs_to_tensor(batch)
        actions, logps = [], []
        torch.manual_seed(997)
        model.policy.set_training_mode(False)
        with torch.no_grad():
            for i in range(0, 256, 4):
                distribution = model.policy.get_distribution({k: v[i:i+4] for k, v in tensors.items()})
                action = distribution.get_actions(deterministic=False)
                actions.append(action)
                logps.append(distribution.log_prob(action))
            action = torch.cat(actions)
            old = torch.cat(logps)
            result = []
            model.policy.set_training_mode(True)
            for size in (1, 4, 16, 64, 256):
                recomputed = []
                for i in range(0, 256, size):
                    _, logp, _ = model.policy.evaluate_actions({k: v[i:i+size] for k, v in tensors.items()}, action[i:i+size])
                    recomputed.append(logp)
                delta = torch.cat(recomputed) - old
                result.append(dict(batch_size=size, max_absolute_logprob_difference=float(delta.abs().max()),
                    approximate_kl=float((torch.exp(delta) - 1 - delta).mean()),
                    clip_fraction=float((torch.abs(torch.exp(delta) - 1) > .2).float().mean())))
        report = dict(run=str(a.run), policy_seed=manifest['seed'], observations=256, initial_state_id=30,
            model_sha256=hashlib.sha256((a.run/'final_model.zip').read_bytes()).hexdigest(),
            normalization_sha256=hashlib.sha256((a.run/'final_vecnormalize.pkl').read_bytes()).hexdigest(),
            runtime=fingerprint(), cases=result,
            tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32, cudnn=torch.backends.cudnn.allow_tf32),
            passed=all(x['approximate_kl'] < 1e-4 and x['clip_fraction'] == 0 for x in result),
            scope='No optimizer updates; eval-mode batch-4 action log probabilities versus train-mode recomputation. '
                  'Limited numerical consistency check, not proof of whole-training correctness.')
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x') as f:json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        if not report['passed']:
            raise RuntimeError('Frozen policy probabilities disagree; investigate before new research')
    finally:
        norm.close()


if __name__ == '__main__':
    main()
