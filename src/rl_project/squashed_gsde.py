"""Tanh gSDE action mapping with explicitly bounded-action diagnostics."""
import copy
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from rl_project.native_train import NativeEvaluation

EXPERIMENT = 'bowl_squashed_gsde_target_kl_v1'
SETTINGS = dict(log_std_init=-1.4, sde_sample_freq=8, full_std=True,
                use_expln=False, squash_output=True)
_QUADRATURE = {n:np.polynomial.hermite.hermgauss(n) for n in (128,256)}


def exploration_parameters(control):
    result = copy.deepcopy(control)
    if (not result.get('use_sde') or result.get('sde_sample_freq')!=8
            or result['policy_kwargs'].get('squash_output') is not False):
        raise ValueError('Require unsquashed gSDE control')
    result['policy_kwargs']['squash_output'] = True
    return result


def refresh_replay_noise(model, step, sampled, batch_size=1):
    if sampled and model.use_sde:
        if model.sde_sample_freq != 8:
            raise ValueError('Unexpected exploration refresh interval')
        if step % 8 == 0:
            model.policy.reset_noise(batch_size)


def validate_replay_exploration(model, config):
    spec = config['exploration']
    if (not model.use_sde or model.sde_sample_freq != 8 or not model.policy.squash_output
            or {k:spec[k] for k in SETTINGS} != SETTINGS
            or any(model.policy_kwargs.get(k)!=v for k,v in SETTINGS.items() if k!='sde_sample_freq')
            or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=spec['source_sha256']):
        raise ValueError('Squashed exploration settings or source changed')


def bounded_moments(mean, std, nodes):
    """Deterministic Gauss-Hermite moments of tanh(Normal), in float64."""
    x,w = _QUADRATURE[nodes]
    actions = np.tanh(np.asarray(mean,dtype=np.float64)[...,None]
                      + np.sqrt(2)*np.asarray(std,dtype=np.float64)[...,None]*x)
    weights = w/np.sqrt(np.pi)
    expected = np.sum(actions*weights,axis=-1)
    variance = np.sum((actions-expected[...,None])**2*weights,axis=-1)
    return expected,np.sqrt(np.maximum(0,variance))


def marginal_noise_statistics(model, observations):
    """No RNG draws or normalization updates; latent std is labeled separately."""
    mode = model.policy.training
    model.policy.set_training_mode(False)
    try:
        with torch.no_grad():
            tensors = model.policy.obs_to_tensor(observations)[0]
            normal = model.policy.get_distribution(tensors).distribution
            mean,latent_std = normal.mean.double(),normal.stddev.double()
            def tails(threshold):
                # Evaluate both tails directly rather than subtracting nearly equal CDFs.
                return .5*torch.erfc((threshold-mean)/(latent_std*np.sqrt(2))) + .5*torch.erfc((threshold+mean)/(latent_std*np.sqrt(2)))
            means,stds = mean.cpu().numpy(),latent_std.cpu().numpy()
            a,b = bounded_moments(means,stds,128),bounded_moments(means,stds,256)
            error = max(float(np.max(np.abs(a[i]-b[i]))) for i in (0,1))
            actual = b[1]
            return dict(marginal_std_mean=float(actual.mean()),marginal_std_min=float(actual.min()),
                        marginal_std_max=float(actual.max()),expected_outside_bounds_fraction=0.,
                        latent_std_mean=float(latent_std.mean()),latent_abs_mean_max=float(mean.abs().max()),
                        expected_saturation_fraction=float(tails(float(np.arctanh(.999999))).mean()),
                        expected_inverse_clamp_fraction=float(tails(float(np.arctanh(1-np.finfo(np.float32).eps))).mean()),
                        quadrature_128_256_max_abs_difference=error)
    finally:
        model.policy.set_training_mode(mode)


class ExplorationEvaluation(NativeEvaluation):
    def __init__(self,env,output,interval,retained):
        super().__init__(env,output,interval,retained)
        self.noise_file = (output/'action_noise.csv').open('w',newline='')
        self.noise_writer = csv.DictWriter(self.noise_file,fieldnames=[
            'step','marginal_std_mean','marginal_std_min','marginal_std_max','expected_outside_bounds_fraction',
            'latent_std_mean','latent_abs_mean_max','expected_saturation_fraction',
            'expected_inverse_clamp_fraction','quadrature_128_256_max_abs_difference'])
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
