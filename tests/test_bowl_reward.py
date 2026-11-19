"""Check bowl potential shaping independently of the training policy."""
import unittest
import numpy as np

from rl_project.bowl_reward_train import BowlProgressReward
from rl_project.ladder_env import LadderEnv
from rl_project.reward_train import GAMMA


class BowlRewardTest(unittest.TestCase):
    def test_transition_and_timeout(self):
        sparse = LadderEnv("place_bowl", "train", 4)
        shaped = BowlProgressReward(LadderEnv("place_bowl", "train", 4))
        self.addCleanup(sparse.close)
        self.addCleanup(shaped.close)
        options = {"initial_state_id": 0}
        a, _ = sparse.reset(seed=701, options=options)
        b, _ = shaped.reset(seed=701, options=options)
        np.testing.assert_array_equal(a, b)
        initial = shaped.previous
        total = 0
        rng = np.random.default_rng(42)
        for t in range(4):
            action = rng.uniform(-1, 1, 7)
            a, native, done, timeout, info = sparse.step(action)
            b, reward, sd, st, si = shaped.step(action)
            np.testing.assert_array_equal(a, b)
            self.assertEqual((done, timeout, info["goal_gap"]), (sd, st, si["goal_gap"]))
            self.assertEqual(si["native_return"], 0)
            total += GAMMA**t * (reward - native)
        self.assertTrue(timeout)
        self.assertFalse(done)
        self.assertAlmostEqual(total, GAMMA**4 * shaped.previous - initial)

    def test_success_and_input_isolation(self):
        shaped = BowlProgressReward(LadderEnv("place_bowl", "train", 250))
        self.addCleanup(shaped.close)
        shaped.reset(seed=701, options={"initial_state_id": 0})
        native = shaped.env.native
        sim = native.sim
        # Compare both fixtures after updating derived kinematics.
        sim.forward()
        observation = shaped.env._observation()
        joint = native.objects_dict["akita_black_bowl_1"].joints[0]
        qpos = sim.data.get_joint_qpos(joint).copy()
        qpos[:3] = sim.data.get_site_xpos("wooden_cabinet_1_top_region")
        sim.data.set_joint_qpos(joint, qpos)
        sim.forward()
        np.testing.assert_array_equal(observation, shaped.env._observation())
        self.assertTrue(shaped.env.control.check_success())
        initial = shaped.previous
        _, reward, done, timeout, info = shaped.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(timeout)
        self.assertEqual(info["native_return"], 1)
        self.assertAlmostEqual(reward, 1 - initial)
