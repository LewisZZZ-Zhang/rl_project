"""Engineering gate for SB3's tanh gSDE; no fixture score is a LIBERO result."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import TanhBijector
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from check_gsde_pipeline import CapturedTimeout, fixed_sequence, policy_hash
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT


class RecordedFixture(CapturedTimeout):
    def step(self, action):
        self.last_action = action.copy()
        return super().step(action)


class MappingCheck(BaseCallback):
    def __init__(self):
        super().__init__()
        self.transitions = 0

    def _on_step(self):
        actions = self.locals['actions']
        executed = np.stack(self.training_env.get_attr('last_action'))
        assert np.isfinite(actions).all() and (np.abs(actions) <= 1).all()
        # SB3 rescales [-1,1] back to the LIBERO bounds; allow FP32 roundoff.
        np.testing.assert_allclose(actions, executed, rtol=0, atol=1.2e-7)
        self.transitions += len(actions)
        return True


def distribution_measurement(model, observations):
    """Separate latent Normal statistics from the bounded commands actually sent."""
    model.policy.set_training_mode(False)
    tensors = model.policy.obs_to_tensor(observations)[0]
    samples = []
    inversion_errors = []
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(441)
        for _ in range(128):
            model.policy.reset_noise(len(observations['state']))
            distribution = model.policy.get_distribution(tensors)
            latent = distribution.distribution.mean + distribution.get_noise(distribution._latent_sde)
            policy_actions = distribution.get_actions()
            expected = torch.tanh(latent) if model.policy.squash_output else latent
            assert torch.equal(policy_actions, expected)
            commands = model.policy.unscale_action(policy_actions.cpu().numpy()) if model.policy.squash_output else np.clip(policy_actions.cpu().numpy(), -1, 1)
            samples.append(commands)
            if model.policy.squash_output:
                inversion_errors.append((TanhBijector.inverse(policy_actions)-latent).abs().cpu().numpy())
        normal = distribution.distribution
        normal_mean, normal_std = normal.mean.cpu().numpy(), normal.stddev.cpu().numpy()
    actions = np.stack(samples)
    result = dict(latent_std_mean=float(normal_std.mean()), latent_abs_mean_max=float(np.abs(normal_mean).max()),
                  executed_action_empirical_std_mean=float(actions.std(axis=0).mean()),
                  executed_action_saturation_fraction=float((np.abs(actions)>=.999999).mean()),
                  executed_action_abs_ge_point95_fraction=float((np.abs(actions)>=.95).mean()),
                  executed_action_outside_bounds_fraction=float((np.abs(actions)>1).mean()),
                  observation_count=len(observations['state']), samples_per_observation=128)
    if inversion_errors:
        errors = np.stack(inversion_errors)
        result.update(tanh_inverse_max_abs_error=float(errors.max()),
                      tanh_inverse_error_above_point01_fraction=float((errors>.01).mean()))
    return result


def frozen_probability_check(model, observations):
    tensors = model.policy.obs_to_tensor({k:v[:4] for k,v in observations.items()})[0]
    with torch.no_grad():
        model.policy.reset_noise(4)
        actions, _, logprob = model.policy(tensors)
        expanded = {k:v.repeat((64,)+(1,)*(v.ndim-1)) for k,v in tensors.items()}
        _, recomputed, _ = model.policy.evaluate_actions(expanded, actions.repeat(64,1))
        delta = recomputed-logprob.repeat(64)
        kl = float((torch.expm1(delta)-delta).mean())
        assert torch.isfinite(recomputed).all() and np.isfinite(kl) and abs(kl)<1e-4
    return dict(approx_kl_4_to_256=kl, max_abs_logprob_difference=float(delta.abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config_path = ROOT/'configs/native-5090/gsde/formal.json'
    config = json.loads(config_path.read_text())
    if not torch.cuda.is_available() or fingerprint()!=config['fingerprint']:
        raise RuntimeError('Require unchanged 5090 native runtime')
    torch.set_num_threads(1)
    capture_path = ROOT/'outputs/gsde/pipeline_scale_matched/captured_training_observations.npz'
    source_checks = json.loads((ROOT/'doc/results/gsde/preflight/pipeline_scale_matched.json').read_text())
    assert hashlib.sha256(capture_path.read_bytes()).hexdigest()==source_checks['capture']['sha256']
    with np.load(capture_path) as archive:
        dataset = {key:archive[key] for key in archive.files}
    raw = DummyVecEnv([lambda i=i:RecordedFixture(dataset,8*i) for i in range(4)])
    norm = VecNormalize(raw,norm_reward=False,norm_obs_keys=['state'])
    norm.obs_rms['state'].update(dataset['state'])
    norm.training = False
    observations = norm.normalize_obs(copy.deepcopy(dataset))
    result = dict(engineering_only=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixture_source_sha256=hashlib.sha256((ROOT/'scripts/check_gsde_pipeline.py').read_bytes()).hexdigest(),
                  control_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  fingerprint=fingerprint(), capture=source_checks['capture'],
                  intervention='Only policy_kwargs.squash_output False -> True; fresh policy otherwise unchanged.',
                  note='Shared weights diagnose the action map, not task performance. Synthetic timeout rewards and normalization never enter formal LIBERO training.')
    try:
        control = PPO('MultiInputPolicy',norm,seed=997,verbose=0,**copy.deepcopy(config['ppo_parameters']))
        params = copy.deepcopy(config['ppo_parameters'])
        params['policy_kwargs']['squash_output'] = True
        model = PPO('MultiInputPolicy',norm,seed=997,verbose=0,**params)
        assert policy_hash(control.policy)==policy_hash(model.policy)
        result['initial'] = {label:distribution_measurement(item,observations)
                             for label,item in [('hard_clip',control),('tanh',model)]}
        result['initial_frozen_logprob'] = frozen_probability_check(model,observations)
        batch = {k:v[:4] for k,v in observations.items()}
        sequence = fixed_sequence(model,batch,808,8)
        assert all(np.array_equal(sequence[start],sequence[start+i]) for start in (0,8,16) for i in range(8))
        assert not np.array_equal(sequence[0],sequence[8])
        # Audit the actual PPO rollout buffer and environment mapping.
        callback = MappingCheck()
        before = policy_hash(model.policy)
        norm.training = True
        model.learn(2048,callback=callback)
        assert callback.transitions==2048 and policy_hash(model.policy)!=before
        assert np.isfinite(model.rollout_buffer.log_probs).all()
        assert (np.abs(model.rollout_buffer.actions)<=1).all()
        norm.training = False
        current = norm.reset()
        result['after_fixture_frozen_logprob'] = frozen_probability_check(model,current)
        result['after_fixture'] = distribution_measurement(model,norm.normalize_obs(copy.deepcopy(dataset)))
        model.save(args.output/'model')
        norm.save(args.output/'vecnormalize.pkl')
        restored_norm = VecNormalize.load(args.output/'vecnormalize.pkl',
            DummyVecEnv([lambda i=i:RecordedFixture(dataset,8*i) for i in range(4)]))
        try:
            restored_norm.training = False
            restored_norm.norm_reward = False
            restored_obs = restored_norm.reset()
            assert all(np.array_equal(current[k],restored_obs[k]) for k in current)
            restored = PPO.load(args.output/'model.zip',device='cuda')
            assert restored.policy.squash_output and restored.use_sde and restored.sde_sample_freq==8
            assert policy_hash(restored.policy)==policy_hash(model.policy)
            assert np.array_equal(model.predict(current,deterministic=True)[0],restored.predict(restored_obs,deterministic=True)[0])
            assert np.array_equal(fixed_sequence(model,current,809,8),fixed_sequence(restored,restored_obs,809,8))
        finally:
            restored_norm.close()
        # Boundary stress: finite likelihood is distinct from accurate invertibility.
        latent = torch.tensor([-20.,-10.,-8.,-5.,0.,5.,8.,10.,20.],device='cuda')
        bounded = torch.tanh(latent)
        inverse = TanhBijector.inverse(bounded)
        result['fp32_boundary_stress'] = dict(latent=latent.cpu().tolist(),bounded=bounded.cpu().tolist(),
            recovered_latent=inverse.cpu().tolist(),
            limitation='FP32 tanh loses invertibility near +/-1. Finite PPO probabilities alone do not prove accurate tail likelihoods.')
        result.update(passed=True,synthetic_training_steps=2048,noise_hold_and_refresh_checked=True,
            policy_updated=True,ppo_environment_action_mapping_checked=True,rollout_logprobs_finite=True,
            reload_normalization_exact=True,reload_deterministic_actions_exact=True,
            reload_sampled_sequence_exact=True,final_policy_sha256=policy_hash(model.policy))
        (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
    except BaseException as error:
        result.update(passed=False,error=repr(error))
        (args.output/'failure.json').write_text(json.dumps(result,indent=2)+'\n')
        raise
    finally:
        norm.close()


if __name__=='__main__':
    main()
