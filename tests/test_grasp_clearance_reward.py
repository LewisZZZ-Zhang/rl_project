"""Check candidate feedback semantics and its unchanged simulator/terminal behavior."""
import unittest
import numpy as np
from rl_project.grasp_clearance_reward import GraspClearanceReward, potential_value
from rl_project.ladder_env import LadderEnv
from rl_project.reward_train import GAMMA


class GraspClearanceTest(unittest.TestCase):
    def test_clearance_credit_requires_current_contact(self):
        # Hold the other reward features fixed to isolate the intended gate.
        self.assertEqual(potential_value(.05, .25, .20, False), potential_value(.05, .25, 0, False))
        self.assertGreater(potential_value(.05, .25, 0, True), potential_value(.05, .25, .20, True))
        for distance in (0., .1, 1., 100.):
            for height in (-1., 0., .2, 1.):
                for grasp in (False, True):
                    value = potential_value(distance, distance, height, grasp)
                    self.assertTrue(-1.0 <= value <= 0.0)

    def test_transitions_observations_and_timeout_telescoping(self):
        plain = LadderEnv('place_bowl', 'train', 4)
        shaped = GraspClearanceReward(LadderEnv('place_bowl', 'train', 4))
        self.addCleanup(plain.close)
        self.addCleanup(shaped.close)
        a, _ = plain.reset(seed=701, options={'initial_state_id': 0})
        b, _ = shaped.reset(seed=701, options={'initial_state_id': 0})
        np.testing.assert_array_equal(a, b)
        initial, total = shaped.previous, 0.
        rng = np.random.default_rng(42)
        for step in range(4):
            action = rng.uniform(-1, 1, 7)
            a, reward, done, timeout, info = plain.step(action)
            b, transformed, sd, st, si = shaped.step(action)
            np.testing.assert_array_equal(a, b)
            self.assertEqual((done, timeout, info['goal_gap']), (sd, st, si['goal_gap']))
            total += GAMMA**step*(transformed-reward)
        self.assertTrue(timeout)
        self.assertFalse(done)
        self.assertAlmostEqual(total, GAMMA**4*shaped.previous-initial)

    def test_native_success_and_no_object_state_leak(self):
        shaped = GraspClearanceReward(LadderEnv('place_bowl', 'train', 250))
        self.addCleanup(shaped.close)
        shaped.reset(seed=701, options={'initial_state_id': 0})
        native = shaped.env.native
        sim = native.sim
        sim.forward()
        before = shaped.env._observation()
        joint = native.objects_dict['akita_black_bowl_1'].joints[0]
        qpos = sim.data.get_joint_qpos(joint).copy()
        qpos[:3] = sim.data.get_site_xpos('wooden_cabinet_1_top_region')
        sim.data.set_joint_qpos(joint, qpos)
        sim.forward()
        np.testing.assert_array_equal(before, shaped.env._observation())
        prior = shaped.previous
        _, reward, done, timeout, info = shaped.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(timeout)
        self.assertEqual(info['native_return'], 1.)
        self.assertAlmostEqual(reward, 1.-prior)
