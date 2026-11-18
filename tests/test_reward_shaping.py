"""Regression checks for the matched drawer training reward."""
import unittest
import numpy as np
from rl_project.ladder_env import LadderEnv
from rl_project.reward_train import GAMMA, ProgressReward


class DrawerRewardTest(unittest.TestCase):
    def test_matched_transition_and_timeout(self):
        sparse = LadderEnv("open_drawer", "train", 4)
        shaped = ProgressReward(LadderEnv("open_drawer", "train", 4))
        self.addCleanup(sparse.close)
        self.addCleanup(shaped.close)
        opts = {"initial_state_id": 0}
        s, _ = sparse.reset(seed=601, options=opts)
        v, _ = shaped.reset(seed=601, options=opts)
        np.testing.assert_array_equal(s, v)
        first = shaped.previous
        discounted = 0
        rng = np.random.default_rng(42)
        for t in range(4):
            action = rng.uniform(-1, 1, size=7)
            s, r, done, timeout, info = sparse.step(action)
            v, sr, sd, st, si = shaped.step(action)
            np.testing.assert_array_equal(s, v)
            self.assertEqual((done, timeout, info["goal_gap"]), (sd, st, si["goal_gap"]))
            self.assertEqual(si["native_return"], 0)
            discounted += GAMMA**t * (sr - r)
        self.assertTrue(timeout)
        self.assertFalse(done)
        self.assertNotEqual(discounted, 0)
        self.assertAlmostEqual(discounted, GAMMA**4 * shaped.previous - first)

    def test_moving_handle_and_native_success(self):
        env = ProgressReward(LadderEnv("open_drawer", "train", 250))
        self.addCleanup(env.close)
        _, info = env.reset(seed=602, options={"initial_state_id": 1})
        sim = env.env.native.sim
        before = sim.data.geom_xpos[env.handle].copy()
        sim.data.set_joint_qpos(env.env.joint, -0.15)
        sim.forward()
        self.assertAlmostEqual(np.linalg.norm(sim.data.geom_xpos[env.handle] - before), 0.15)
        self.assertGreater(env.potential(env.env._info()), env.previous)
        prior = env.previous
        _, reward, done, timeout, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(timeout)
        self.assertEqual(info["native_return"], 1)
        self.assertAlmostEqual(reward, 1 - prior)
