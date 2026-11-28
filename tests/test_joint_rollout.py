"""Verify task balance, sample alignment and independent temporal credit."""

import unittest
import gymnasium as gym
import numpy as np
import torch

from rl_project.joint_rollout import JointDictRolloutBuffer, balanced_indices


class JointRolloutTests(unittest.TestCase):
    """Exercise actual SB3 storage and return computation with known trajectories."""

    def test_balanced_complete_epoch(self):
        """Every transition appears once, without dropping short final batches."""
        tasks = ['T1', 'T1', 'T2', 'T2', 'T3', 'T3', 'T4', 'T4']
        batches = list(balanced_indices(tasks, 4, 8, np.random.default_rng(7)))
        np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(32))
        for indices in batches:
            self.assertEqual(np.unique(np.repeat(tasks, 4)[indices], return_counts=True)[1].tolist(), [2]*4)
        for args in [(tasks, 4, 7), (tasks[:-1], 4, 8), (tasks, 3, 16)]:
            with self.assertRaises(ValueError):list(balanced_indices(*args))

    def test_gae_and_pairing_remain_per_environment(self):
        """Task 2 resets independently; sampled actions stay paired with observations."""
        obs = gym.spaces.Dict({'state': gym.spaces.Box(-1000, 1000, (1,), np.float32)})
        buf = JointDictRolloutBuffer(3, obs, gym.spaces.Box(-1000, 1000, (1,), np.float32),
                                    device='cpu', n_envs=4, gamma=1, gae_lambda=1,
                                    env_tasks=['T1','T2','T3','T4'])
        for step in range(3):
            marker = (np.arange(4)*100 + step).astype(np.float32)[:,None]
            buf.add({'state':marker}, marker+10, np.arange(1,5,dtype=np.float32),
                    np.array([step==0,step in (0,1),step==0,step==0]), torch.zeros(4), torch.zeros(4))
        buf.compute_returns_and_advantage(torch.zeros(4), np.ones(4,dtype=bool))
        np.testing.assert_array_equal(buf.returns, [[3,2,9,12],[2,4,6,8],[1,2,3,4]])
        for _ in range(2):
            seen=[]
            for batch in buf.get(4):
                np.testing.assert_array_equal(batch.actions.numpy(), batch.observations['state'].numpy()+10)
                markers=batch.observations['state'].numpy().ravel()
                self.assertEqual(sorted((markers//100).astype(int)),[0,1,2,3]);seen.extend(markers)
            self.assertEqual(len(set(seen)),12)


if __name__ == '__main__':
    unittest.main()
