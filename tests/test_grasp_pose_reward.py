"""Check geometric guidance, unchanged physics and potential-based terminal rules."""
import unittest
import numpy as np

from rl_project.grasp_pose_reward import (
    GraspPoseReward, GRASP_OFFSET, TARGET_ORIENTATIONS, orientation_alignment, potential_value,
)
from rl_project.grasp_clearance_reward import potential_value as old_potential
from rl_project.ladder_env import LadderEnv
from rl_project.reward_train import GAMMA


class GraspPoseTest(unittest.TestCase):
    def test_equivalent_fingers_and_wrong_approach(self):
        for rotation in TARGET_ORIENTATIONS:
            self.assertEqual(orientation_alignment(rotation),1.)
        self.assertEqual(orientation_alignment(np.eye(3)),0.)
        reset_like=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
        self.assertEqual(orientation_alignment(reset_like),.5)
        self.assertGreater(potential_value(0,1,.25,.2,False),
                           potential_value(np.linalg.norm(GRASP_OFFSET),1,.25,.2,False))
        self.assertGreater(potential_value(.02,1,.25,.2,False),
                           potential_value(.02,.5,.25,.2,False))

    def test_only_reach_changes_and_bounds(self):
        for distance in (0., .05, 1., 100.):
            for goal in (0., .25, 100.):
                for deficit in (-1.,0.,.2,10.):
                    for grasp in (False,True):
                        for alignment in (0.,.2,.5,1.):
                            value=potential_value(distance,alignment,goal,deficit,grasp)
                            self.assertGreaterEqual(value,-1.)
                            self.assertLessEqual(value,0.)
                            expected_delta=.2*(1-np.tanh(distance/.18))*(alignment-1)
                            self.assertAlmostEqual(value-old_potential(distance,goal,deficit,grasp),expected_delta)
        self.assertEqual(potential_value(.05,.5,.25,.2,False),
                         potential_value(.05,.5,.25,0.,False))

    def test_observations_physics_and_timeout_telescoping(self):
        plain=LadderEnv('place_bowl','train',4,True)
        shaped=GraspPoseReward(LadderEnv('place_bowl','train',4,True))
        self.addCleanup(plain.close);self.addCleanup(shaped.close)
        a,ia=plain.reset(seed=997,options={'initial_state_id':4})
        b,ib=shaped.reset(seed=997,options={'initial_state_id':4})
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        initial=shaped.previous;total=0.
        rng=np.random.default_rng(72)
        for step in range(4):
            action=rng.uniform(-1,1,7)
            a,reward,done,timeout,info=plain.step(action)
            b,transformed,sd,st,si=shaped.step(action)
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(plain.native.sim.data.qpos,shaped.env.native.sim.data.qpos)
            np.testing.assert_array_equal(plain.native.sim.data.qvel,shaped.env.native.sim.data.qvel)
            self.assertEqual((done,timeout,info['goal_gap']),(sd,st,si['goal_gap']))
            total+=GAMMA**step*(transformed-reward)
        self.assertTrue(timeout);self.assertFalse(done)
        self.assertAlmostEqual(total,GAMMA**4*shaped.previous-initial)

    def test_native_terminal_and_robot_state(self):
        shaped=GraspPoseReward(LadderEnv('place_bowl','train',250))
        self.addCleanup(shaped.close)
        shaped.reset(seed=997,options={'initial_state_id':4})
        native=shaped.env.native;sim=native.sim
        # Refresh derived kinematics on both sides of the object-only change.
        sim.forward()
        before=shaped.env._observation()
        joint=native.objects_dict['akita_black_bowl_1'].joints[0]
        qpos=sim.data.get_joint_qpos(joint).copy()
        qpos[:3]=sim.data.get_site_xpos('wooden_cabinet_1_top_region')
        sim.data.set_joint_qpos(joint,qpos);sim.forward()
        np.testing.assert_array_equal(before,shaped.env._observation())
        prior=shaped.previous
        _,reward,done,timeout,info=shaped.step(np.zeros(7))
        self.assertTrue(done);self.assertFalse(timeout)
        self.assertEqual(info['native_return'],1.)
        self.assertAlmostEqual(reward,1.-prior)


if __name__=='__main__':unittest.main()
