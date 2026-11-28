"""Task-balanced minibatches without changing SB3's per-environment GAE."""

import numpy as np
from stable_baselines3.common.buffers import DictRolloutBuffer


def balanced_indices(env_tasks, steps, batch_size, rng=np.random):
    """Visit every env-major transition once, with equal task counts per batch."""
    tasks = np.asarray(env_tasks)
    labels, counts = np.unique(tasks, return_counts=True)
    total = len(tasks) * steps
    if (len(labels) != 4 or len(set(counts)) != 1 or steps < 1
            or batch_size < 4 or batch_size % 4 or total % batch_size):
        raise ValueError('Require four equally sampled tasks and divisible full batches')
    flattened_tasks = np.repeat(tasks, steps)  # SB3 swap_and_flatten is env-major.
    orders = [rng.permutation(np.flatnonzero(flattened_tasks == task)) for task in labels]
    per_task = batch_size // 4
    for first in range(0, len(orders[0]), per_task):
        yield rng.permutation(np.concatenate([order[first:first + per_task] for order in orders]))


class JointDictRolloutBuffer(DictRolloutBuffer):
    """Keep stock returns/advantages; change only the PPO minibatch permutation."""

    def __init__(self, *args, env_tasks, **kwargs):
        """Bind immutable task identities to vector slots, outside policy inputs."""
        self.env_tasks = tuple(env_tasks)
        self.sampled_batches = 0
        super().__init__(*args, **kwargs)
        if len(self.env_tasks) != self.n_envs:
            raise ValueError('Each environment slot needs exactly one task')

    def get(self, batch_size=None):
        """Yield equal task mixtures, preserving all observation/action pairings."""
        if not self.full:
            raise ValueError('Only complete on-policy rollouts may be sampled')
        if not self.generator_ready:
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            for name in ('actions', 'values', 'log_probs', 'advantages', 'returns'):
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])
            self.generator_ready = True
        size = batch_size or self.buffer_size * self.n_envs
        for indices in balanced_indices(self.env_tasks, self.buffer_size, size):
            labels, counts = np.unique(np.repeat(self.env_tasks, self.buffer_size)[indices], return_counts=True)
            if len(labels) != 4 or not np.all(counts == size // 4):
                raise AssertionError('Unbalanced joint minibatch')
            self.last_batch_task_counts = dict(zip(labels.tolist(), counts.tolist()))
            self.sampled_batches += 1
            yield self._get_samples(indices)
