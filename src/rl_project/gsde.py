"""Frozen gSDE settings, marginal-noise diagnostics and explicit replay refresh."""
import copy
import csv
import hashlib
from pathlib import Path

import torch
from rl_project.native_train import NativeEvaluation

EXPERIMENT = 'bowl_gsde_target_kl_v1'
SETTINGS = dict(log_std_init=-1.4, sde_sample_freq=8, full_std=True,
                use_expln=False, squash_output=False)


def exploration_parameters(control):
    result = copy.deepcopy(control)
    if result.get('use_sde', False):
        raise ValueError('Control already uses gSDE')
    result.update(use_sde=True, sde_sample_freq=SETTINGS['sde_sample_freq'])
    result['policy_kwargs'].update({k:v for k,v in SETTINGS.items() if k != 'sde_sample_freq'})
    return result


def refresh_replay_noise(model, step, sampled, batch_size=1):
    if sampled and model.use_sde:
        if model.sde_sample_freq != SETTINGS['sde_sample_freq']:
            raise ValueError('Unexpected gSDE replay refresh interval')
        if step % model.sde_sample_freq == 0:
            model.policy.reset_noise(batch_size)


def validate_replay_exploration(model, config):
    spec = config.get('exploration')
    if spec is None:
        if model.use_sde:
            raise ValueError('Unplanned gSDE policy')
        return
    if (not model.use_sde or model.sde_sample_freq != SETTINGS['sde_sample_freq']
            or {k:spec[k] for k in SETTINGS} != SETTINGS
            or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != spec['source_sha256']):
        raise ValueError('Replay exploration source or settings changed')


def marginal_noise_statistics(model, observations):
    """Analytic current-observation marginals; never draw actions or update normalization."""
    mode = model.policy.training
    model.policy.set_training_mode(False)
    try:
        with torch.no_grad():
            tensors = model.policy.obs_to_tensor(observations)[0]
            normal = model.policy.get_distribution(tensors).distribution
            std = normal.stddev
            outside = normal.cdf(-torch.ones_like(std)) + 1-normal.cdf(torch.ones_like(std))
            return dict(marginal_std_mean=float(std.mean()), marginal_std_min=float(std.min()),
                        marginal_std_max=float(std.max()), expected_outside_bounds_fraction=float(outside.mean()))
    finally:
        model.policy.set_training_mode(mode)


class ExplorationEvaluation(NativeEvaluation):
    """Retain native evaluations and separately describe actual marginal action noise."""
    def __init__(self, env, output, interval, retained):
        super().__init__(env,output,interval,retained)
        self.noise_file = (output/'action_noise.csv').open('w',newline='')
        self.noise_writer = csv.DictWriter(self.noise_file,fieldnames=[
            'step','marginal_std_mean','marginal_std_min','marginal_std_max','expected_outside_bounds_fraction'])
        self.noise_writer.writeheader()

    def _record_noise(self):
        self.noise_writer.writerow(dict(step=self.model.num_timesteps,
                                       **marginal_noise_statistics(self.model,self.model._last_obs)))
        self.noise_file.flush()

    def _on_rollout_start(self):
        self._record_noise()

    def _on_training_end(self):
        self._record_noise()
        super()._on_training_end()
        self.noise_file.close()
