"""Supervised actor initialization for the unchanged native-reward PPO model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rl_project.paths import ROOT


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def protected_hash(policy):
    """Hash critic heads and exploration scale, which BC must not update."""
    digest = hashlib.sha256()
    for name, value in sorted(policy.state_dict().items()):
        if name.startswith(('mlp_extractor.value_net.', 'value_net.')) or name == 'log_std':
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def initialize_actor(model, norm, spec, output, task, seed, allow_probe=False):
    """Fit fixed-std Gaussian means with MSE; keep PPO state entirely fresh."""
    root, output = Path(spec['cache']), Path(output)
    manifest = json.loads((root/'dataset.json').read_text())
    if not manifest['complete'] or manifest['task'] != task or (manifest['engineering_only'] and not allow_probe):
        raise ValueError('Require completed matching research demonstration cache')
    for key, name in [('encoder_source_sha256', 'multimodal_encoder.py'),
                      ('environment_source_sha256', 'report_native_env.py')]:
        if manifest[key] != file_sha(ROOT/'src/rl_project'/name):
            raise ValueError('Offline and online visual/state input implementations differ')
    if spec.get('loss') != 'action_mean_mse' or spec.get('log_std') != 'unchanged':
        raise ValueError('This BC arm keeps the paired PPO exploration scale unchanged')
    if spec['epochs'] < 1 or spec['batch_size'] < 1:
        raise ValueError('Positive BC epochs/batch required')
    if model.num_timesteps or model._n_updates or model.policy.optimizer.state:
        raise ValueError('BC initialization requires a fresh PPO learner')
    for name, expected in manifest['files'].items():
        if file_sha(root/name) != expected:
            raise ValueError(f'Changed demonstration cache: {name}')
    arrays = {k: np.load(root/f'{k}.npy', mmap_mode='r') for k in ('agentview','wrist','state','actions')}
    with np.load(root/'language.npz') as f:
        language, mask = f['language'].copy(), f['language_mask'].copy()
    split = lambda kind: np.array([j for row in manifest['episodes'] if row['split'] == kind
                                   for j in range(row['start'],row['stop'])], dtype=np.int64)
    train, validation = split('train'), split('validation')
    if not len(train) or (not len(validation) and not allow_probe):
        raise ValueError('Require separate training and validation demonstrations')
    if not allow_probe:
        for kind, key in [('train','train_demos'), ('validation','validation_demos')]:
            actual = [int(row['demo'].split('_')[-1]) for row in manifest['episodes'] if row['split'] == kind]
            if actual != spec[key]:
                raise ValueError('Cache split differs from preregistered demonstration IDs')
    norm.obs_rms['state'].update(arrays['state'][train])
    before = protected_hash(model.policy)
    parameters = list(model.policy.features_extractor.parameters()) + list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    if len({id(p) for p in parameters}) != len(parameters):
        raise ValueError('Duplicate shared parameters')
    optimizer = torch.optim.Adam(parameters, lr=spec['learning_rate'], eps=1e-5)
    rng = np.random.default_rng(seed+100000)
    batch_size, updates, rows = spec['batch_size'], 0, []

    def batch(indices):
        state = np.clip((arrays['state'][indices] - norm.obs_rms['state'].mean) /
                        np.sqrt(norm.obs_rms['state'].var + norm.epsilon), -norm.clip_obs, norm.clip_obs).astype(np.float32)
        obs = {k: np.asarray(arrays[k][indices]) for k in ('agentview','wrist')}
        obs.update(state=state, language=np.repeat(language[None],len(indices),axis=0),
                   language_mask=np.repeat(mask[None],len(indices),axis=0))
        return {k: torch.as_tensor(v,device=model.device) for k,v in obs.items()}, torch.as_tensor(
            np.asarray(arrays['actions'][indices]),device=model.device)

    def measure(indices):
        if not len(indices):
            return None
        model.policy.set_training_mode(False)
        total = 0.
        with torch.no_grad():
            for start in range(0,len(indices),batch_size):
                obs, target = batch(indices[start:start+batch_size])
                mean = model.policy.get_distribution(obs).distribution.mean
                total += float((mean-target).square().sum())
        return total / (len(indices)*7)

    with (output/'bc_metrics.jsonl').open('x') as log:
        # BC contains no stochastic layers. Restore torch RNG to preserve the
        # paired PPO action-sampling seed despite future implementation changes.
        with torch.random.fork_rng(devices=[model.device.index or 0] if model.device.type == 'cuda' else []):
            for epoch in range(spec['epochs']+1):
                if epoch:
                    model.policy.set_training_mode(True)
                    order = rng.permutation(train)
                    for first in range(0,len(order),batch_size):
                        obs, target = batch(order[first:first+batch_size])
                        mean = model.policy.get_distribution(obs).distribution.mean
                        loss = (mean-target).square().mean()
                        if not torch.isfinite(loss):
                            raise ValueError('Nonfinite BC loss')
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(parameters, spec['max_grad_norm'])
                        optimizer.step()
                        updates += 1
                row = dict(epoch=epoch, updates=updates, training_mse=measure(train), validation_mse=measure(validation))
                rows.append(row)
                log.write(json.dumps(row)+'\n'); log.flush()
                print(json.dumps(dict(stage='bc', **row)), flush=True)
    optimizer.zero_grad(set_to_none=True)
    if before != protected_hash(model.policy) or model.policy.optimizer.state or model.num_timesteps or model._n_updates:
        raise AssertionError('BC contaminated critic, exploration scale or PPO optimizer/counters')
    result = dict(complete=True, task=task, epochs=spec['epochs'], updates=updates, batch_size=batch_size,
                  learning_rate=spec['learning_rate'], loss='action_mean_mse; Gaussian std unchanged at 1',
                  training_samples=len(train), validation_samples=len(validation), metrics=rows,
                  critic_heads_and_log_std_unchanged=True, ppo_optimizer_empty=True, ppo_steps=0,
                  normalizer_fit_only_training_demos=True, dataset_manifest_sha256=file_sha(root/'dataset.json'),
                  dataset=manifest)
    (output/'bc_initialization.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
