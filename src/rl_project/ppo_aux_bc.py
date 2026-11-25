"""PPO with a separately sampled demonstration NLL on each actual PPO update.

The train method below is adapted from stable-baselines3 2.4.1 PPO.train,
Copyright (c) 2019-2024 Stable Baselines3 contributors, MIT License.
The original ordering is preserved; coefficient zero uses the identical path.
"""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch as th
from torch.nn import functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance

UPSTREAM_TRAIN_SHA256 = '7c8d09940123242f0ac401c5ec2cc858b8bf3339f571c222382f048ffd8306ae'
BATCH_SIZE = 256
RNG_OFFSET = 200000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class DemonstrationStream:
    """Private, reproducible sampling; demonstrations never update online RMS.

    Images/actions are uploaded once. Only the selected raw states are passed
    through the current VecNormalize transform. No simulator reset or RNG call
    occurs here. Index hashes cover little-endian int32, in consumption order.
    """
    def __init__(self, data, norm, device, seed, log_path):
        require(set(data) == {'state', 'agentview', 'wrist', 'actions'}, 'Unexpected BC data keys')
        require(len(data['actions']) == 6369 and data['state'].shape == (6369, 8), 'Unexpected demonstration coverage')
        require(norm.norm_obs_keys == ['state'] and not norm.norm_reward, 'Unexpected normalization')
        require(all(len(v) == 6369 and np.isfinite(v).all() for v in data.values()), 'Invalid BC data')
        self.states = data['state']
        self.images = {k: th.as_tensor(data[k], device=device) for k in ('agentview', 'wrist')}
        self.actions = th.as_tensor(data['actions'], device=device)
        self.norm, self.device, self.seed = norm, device, seed
        self.rng = np.random.default_rng(seed + RNG_OFFSET)
        self.sequence_hash = hashlib.sha256()
        self.steps = 0
        self.log = Path(log_path).open('x')
        self.pending = None

    def loss(self, policy, observations=None):
        require(self.pending is None, 'Uncommitted demonstration batch')
        indices = self.rng.integers(len(self.actions), size=BATCH_SIZE)
        before = float(self.norm.obs_rms['state'].count)
        state = self.norm.normalize_obs({'state': self.states[indices]})['state']
        require(float(self.norm.obs_rms['state'].count) == before, 'Demonstrations updated RMS count')
        gpu_indices = th.as_tensor(indices, device=self.device)
        observations = {k: v[gpu_indices] for k, v in self.images.items()}
        observations['state'] = th.as_tensor(state, device=self.device)
        loss = -policy.get_distribution(observations).log_prob(self.actions[gpu_indices]).mean()
        require(bool(th.isfinite(loss)), 'Nonfinite auxiliary loss')
        self.pending = (indices.astype('<i4').tobytes(), before)
        return loss

    def record_step(self, loss, coefficient, timesteps):
        require(self.pending is not None, 'No demonstration batch for optimizer step')
        raw, norm_count = self.pending
        self.sequence_hash.update(raw)
        self.steps += 1
        row = dict(auxiliary_minibatch=self.steps, ppo_timesteps=int(timesteps),
                   nll=float(loss.detach()), weighted_nll=float(coefficient * loss.detach()),
                   coefficient=float(coefficient), norm_count=norm_count,
                   batch_indices_sha256=hashlib.sha256(raw).hexdigest(),
                   cumulative_indices_sha256=self.sequence_hash.hexdigest())
        self.log.write(json.dumps(row) + '\n')
        self.log.flush()
        self.pending = None

    def accounting(self):
        return dict(auxiliary_minibatches=self.steps, sample_exposures=self.steps * BATCH_SIZE,
                    batch_size=BATCH_SIZE, dataset_transitions=len(self.actions),
                    sample_rng_seed=self.seed + RNG_OFFSET,
                    indices_sha256=self.sequence_hash.hexdigest(),
                    separate_auxiliary_optimizer_steps=0)

    def close(self):
        self.log.close()


class AuxiliaryBCPPO(PPO):
    bc_coefficient = 0.0

    def configure_auxiliary(self, coefficient, data=None, norm=None, log_path=None):
        require(coefficient in (0., .1), 'Protocol permits only zero gate or fixed coefficient 0.1')
        require(self.num_timesteps == self._n_updates == 0 and not self.policy.optimizer.state,
                'Auxiliary experiment must start from the untouched shared initializer')
        require(hashlib.sha256(inspect.getsource(PPO.train).encode()).hexdigest() == UPSTREAM_TRAIN_SHA256,
                'Installed upstream PPO.train changed')
        self.bc_coefficient = float(coefficient)
        self.bc_accounting = dict(auxiliary_minibatches=0, sample_exposures=0,
                                 separate_auxiliary_optimizer_steps=0)
        if coefficient > 0:
            self._bc_stream = DemonstrationStream(data, norm, self.device, self.seed, log_path)
            self.bc_accounting = self._bc_stream.accounting()
        else:
            require(data is None and norm is None and log_path is None,
                    'Zero-coefficient gate must not load or sample demonstration data')

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ['_bc_stream']

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # The auxiliary batch is consumed only for an actual optimizer step,
                # after the original on-policy KL stopping decision.
                if self.bc_coefficient > 0:
                    auxiliary_loss = self._bc_stream.loss(self.policy, rollout_data.observations)
                    loss = loss + self.bc_coefficient * auxiliary_loss

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                if self.bc_coefficient > 0:
                    self._bc_stream.record_step(auxiliary_loss, self.bc_coefficient,
                                                self.num_timesteps)
                    self.bc_accounting = self._bc_stream.accounting()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
