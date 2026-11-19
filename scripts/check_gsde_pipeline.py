"""Engineering-only gSDE checks on captured training images and a synthetic fixture."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT


class CapturedTimeout(gym.Env):
    """Synthetic eight-step episodes; no score from this fixture is a LIBERO result."""
    def __init__(self, observations, offset):
        self.observations, self.offset, self.index = observations, offset, 0
        self.action_space = gym.spaces.Box(-1., 1., (7,), np.float32)
        self.observation_space = gym.spaces.Dict(
            state=gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
            agentview=gym.spaces.Box(0,255,(3,84,84),np.uint8),
            wrist=gym.spaces.Box(0,255,(3,84,84),np.uint8))

    def observation(self):
        i = (self.offset + self.index) % len(self.observations['state'])
        return {key:value[i].copy() for key,value in self.observations.items()}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return self.observation(), {}

    def step(self, action):
        self.index += 1
        return self.observation(), -float(np.square(action).mean()), False, self.index == 8, {}


class RolloutEvents(BaseCallback):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.rollout_events = None

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.rollout_events = list(self.events)


def policy_hash(policy):
    result = hashlib.sha256()
    for name,value in policy.state_dict().items():
        result.update(name.encode() + b'\0' + value.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


def fixed_sequence(model, observation, seed, frequency):
    torch.manual_seed(seed)
    tensors = model.policy.obs_to_tensor(observation)[0]
    actions = []
    with torch.no_grad():
        for step in range(24):
            if model.use_sde and step % frequency == 0:
                model.policy.reset_noise(len(observation['state']))
            action,_,_ = model.policy(tensors)
            actions.append(action.cpu().numpy())
    return np.stack(actions)


def metrics(model, observations):
    tensors = model.policy.obs_to_tensor(observations)[0]
    torch.manual_seed(12345)
    samples = []
    with torch.no_grad():
        distribution = model.policy.get_distribution(tensors)
        means = distribution.distribution.mean.cpu().numpy()
        std = distribution.distribution.stddev.cpu().numpy()
        for _ in range(128):
            if model.use_sde:
                model.policy.reset_noise(len(observations['state']))
            samples.append(model.policy(tensors)[0].cpu().numpy())
    actions = np.stack(samples)
    return dict(log_std_shape=list(model.policy.log_std.shape),
                actual_marginal_std_mean=float(std.mean()), actual_marginal_std_min=float(std.min()),
                actual_marginal_std_max=float(std.max()), empirical_sample_std_mean=float(actions.std(axis=0).mean()),
                preclip_outside_bounds_fraction=float((np.abs(actions)>1).mean()),
                policy_parameters=sum(p.numel() for p in model.policy.parameters())), means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--log-std-init', type=float, default=-1.4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'configs/native-5090/kl-bowl/long.json').read_text())
    if fingerprint() != config['fingerprint'] or not torch.cuda.is_available():
        raise RuntimeError('Require unchanged native 5090 simulation/CUDA runtime')
    torch.set_num_threads(1)
    rng = np.random.default_rng(997)
    env = LadderEnv('place_bowl','train',250,True)
    captured = []
    try:
        for state in range(4):
            obs,_ = env.reset(seed=997+state, options={'initial_state_id':state})
            for _ in range(8):
                captured.append({k:v.copy() for k,v in obs.items()})
                obs,_,terminated,truncated,_ = env.step(rng.uniform(-.2,.2,7).astype(np.float32))
                assert not terminated and not truncated
    finally:
        env.close()
    dataset = {k:np.stack([r[k] for r in captured]) for k in captured[0]}
    np.savez_compressed(args.output/'captured_training_observations.npz', **dataset)
    raw = DummyVecEnv([lambda i=i:CapturedTimeout(dataset,8*i) for i in range(4)])
    norm = VecNormalize(raw,norm_reward=False,norm_obs_keys=['state'])
    norm.obs_rms['state'].update(dataset['state'])
    norm.training = False
    observations = norm.normalize_obs(copy.deepcopy(dataset))
    params = copy.deepcopy(config['ppo_parameters'])
    baseline = PPO('MultiInputPolicy',norm,seed=997,verbose=0,**params)
    result = dict(engineering_only=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        capture=dict(split='train',initial_state_ids=list(range(4)),observations=32,
                     sha256=hashlib.sha256((args.output/'captured_training_observations.npz').read_bytes()).hexdigest()),
        fingerprint=fingerprint(), measurements={},
        note='Initial-scale measurements share mean-network weights for diagnosis only. The synthetic fixture is not LIBERO training. Capture normalization is not transferred into formal runs.')
    try:
        baseline.policy.set_training_mode(False)
        result['measurements']['independent_gaussian'], reference_mean = metrics(baseline, observations)
        candidates = {}
        for label,initial in [('gsde_logstd0',0.),('gsde_logstd_minus2',-2.),
                              ('gsde_selected',args.log_std_init)]:
            settings = copy.deepcopy(params)
            settings.update(use_sde=True,sde_sample_freq=8)
            settings['policy_kwargs'].update(log_std_init=initial,full_std=True,use_expln=False,squash_output=False)
            model = PPO('MultiInputPolicy',norm,seed=997,verbose=0,**settings)
            # Match common tensors only for the initial distribution diagnostic.
            source = baseline.policy.state_dict()
            target = model.policy.state_dict()
            for key in target:
                if key != 'log_std':
                    assert key in source and source[key].shape == target[key].shape
                    target[key] = source[key].clone()
            model.policy.load_state_dict(target)
            model.policy.set_training_mode(False)
            result['measurements'][label],means = metrics(model,observations)
            assert np.array_equal(means,reference_mean)
            candidates[label] = model
        model = candidates['gsde_selected']
        result['selected_candidate'] = dict(log_std_init=args.log_std_init, sde_sample_freq=8,
                                            full_std=True,use_expln=False,squash_output=False)
        batch = {k:v[:4] for k,v in observations.items()}
        sequence = fixed_sequence(model,batch,808,8)
        assert all(np.array_equal(sequence[start],sequence[start+i]) for start in (0,8,16) for i in range(8))
        assert not np.array_equal(sequence[0],sequence[8])
        independent = fixed_sequence(baseline,batch,808,8)
        assert not np.array_equal(independent[0],independent[1])
        result['fixed_observation_noise'] = dict(unchanged_within_8_steps=True,changes_on_refresh=True,
            independent_gaussian_changes_each_step=True,
            warning='Real actions also depend on changing state features; held noise does not repeat the action command.')
        tensors = model.policy.obs_to_tensor(batch)[0]
        with torch.no_grad():
            model.policy.reset_noise(4)
            actions,_,logprob = model.policy(tensors)
            expanded = {key:value.repeat((64,)+(1,)*(value.ndim-1)) for key,value in tensors.items()}
            model.policy.reset_noise(256)
            _,recomputed,_ = model.policy.evaluate_actions(expanded,actions.repeat(64,1))
            delta = recomputed-logprob.repeat(64)
            kl = float(((torch.exp(delta)-1)-delta).mean())
        result['frozen_logprob_approx_kl_4_to_256'] = kl
        assert math_isfinite(kl) and abs(kl)<1e-4
        events = []
        original_reset = model.policy.reset_noise
        def record_reset(n_envs=1):
            events.append(dict(transition=model.num_timesteps,n_envs=n_envs))
            return original_reset(n_envs)
        model.policy.reset_noise = record_reset
        callback = RolloutEvents(events)
        before = policy_hash(model.policy)
        norm.training = True
        model.learn(1024,callback=callback)
        model.policy.reset_noise = original_reset
        expected = [0,0]+list(range(32,1024,32))
        assert callback.rollout_events == [dict(transition=t,n_envs=4) for t in expected]
        assert policy_hash(model.policy) != before
        result['synthetic_rollout_noise_reset_events'] = callback.rollout_events
        norm.training = False
        current = norm.reset()
        model.save(args.output/'model')
        norm.save(args.output/'vecnormalize.pkl')
        restored_norm = VecNormalize.load(args.output/'vecnormalize.pkl',
            DummyVecEnv([lambda i=i:CapturedTimeout(dataset,8*i) for i in range(4)]))
        restored_norm.training = False
        restored_norm.norm_reward = False
        try:
            restored_obs = restored_norm.reset()
            assert all(np.array_equal(current[k],restored_obs[k]) for k in current)
            restored = PPO.load(args.output/'model.zip',device='cuda')
            assert restored.use_sde and restored.sde_sample_freq == 8
            assert policy_hash(restored.policy) == policy_hash(model.policy)
            a,_ = model.predict(current,deterministic=True)
            b,_ = restored.predict(restored_obs,deterministic=True)
            assert np.array_equal(a,b)
            assert np.array_equal(fixed_sequence(model,current,809,8),fixed_sequence(restored,restored_obs,809,8))
        finally:
            restored_norm.close()
        result.update(passed=True,synthetic_training_steps=1024,policy_updated=True,
            reload_normalization_exact=True,reload_deterministic_actions_exact=True,
            reload_sampled_sequence_with_explicit_noise_refresh_exact=True,
            final_policy_sha256=policy_hash(model.policy))
        (args.output/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ['fingerprint','synthetic_rollout_noise_reset_events']},indent=2))
    except BaseException as error:
        result.update(passed=False,error=repr(error))
        (args.output/'failure.json').write_text(json.dumps(result,indent=2)+'\n')
        raise
    finally:
        norm.close()


def math_isfinite(value):
    return bool(np.isfinite(value))


if __name__ == '__main__':
    main()
