"""Guard the native sparse reward contract independently of MuJoCo fixtures."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import gymnasium as gym
import numpy as np

from rl_project.report_native_env import ReportNativeEnv


class ReportNativeContractTest(unittest.TestCase):
    """Ensure success, timeout and reward are never conflated or overwritten."""

    def environment(self, reward, success, horizon=2):
        """Construct just the step adapter around a controlled native transition."""
        env = ReportNativeEnv.__new__(ReportNativeEnv)
        env.episode_done = False
        env.steps = 0
        env.horizon = horizon
        env.initial_state_id = 3
        env.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        env.control = SimpleNamespace(step=Mock(return_value=({}, reward, success, {})),
                                      check_success=Mock(return_value=success))
        env._observation = Mock(return_value={"state": np.zeros(8, np.float32)})
        return env

    def test_success_passes_one_and_stops_immediately(self):
        """The native success reward must survive the wrapper, even at the horizon."""
        env = self.environment(1, True, horizon=1)
        _, reward, terminated, truncated, info = env.step(np.zeros(7))
        self.assertEqual(reward, 1)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["is_success"])
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(7))

    def test_timeout_is_not_success_and_does_not_add_a_reward(self):
        """A time limit must remain a truncation for PPO's value bootstrap."""
        env = self.environment(0, False)
        self.assertEqual(env.step(np.zeros(7))[1:4], (0.0, False, False))
        self.assertEqual(env.step(np.zeros(7))[1:4], (0.0, False, True))
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(7))

    def test_reject_reward_disagreement_and_invalid_actions(self):
        """Fail on old zero-reward substitution or non-seven-dimensional commands."""
        with self.assertRaises(RuntimeError):
            self.environment(0, True).step(np.zeros(7))
        for action in (np.zeros(8), np.full(7, np.nan)):
            with self.assertRaises(ValueError):
                self.environment(0, False).step(action)
        env = self.environment(0, False)
        env.step(np.full(7, 100))
        np.testing.assert_array_equal(env.control.step.call_args.args[0], np.ones(7))


if __name__ == "__main__":
    unittest.main()
