"""Verify the proprioceptive policy input and prevent direct object-state leakage."""

import numpy as np
import pytest

from rl_project.bowl_env import BowlEnv
from rl_project.env import DrawerEnv
from rl_project.proprio import ProprioObservation, quaternion_to_axis_angle


def test_axis_angle_known_rotations():
    """Identity and a 90-degree rotation have known axis-angle representations."""
    np.testing.assert_array_equal(quaternion_to_axis_angle([0, 0, 0, 1]), np.zeros(3))
    np.testing.assert_allclose(quaternion_to_axis_angle([0, 0, np.sqrt(0.5), np.sqrt(0.5)]),
                               [0, 0, np.pi / 2])


@pytest.mark.parametrize("environment", [BowlEnv, DrawerEnv])
def test_robot_sensors_and_object_invariance(environment):
    """Match native robot sensors and remain unchanged when only objects move."""
    env = ProprioObservation(environment())
    try:
        obs, _ = env.reset(seed=17, options={"initial_state_id": 0})
        native = env.unwrapped.native
        sensors = native._get_observations(force_update=True)
        expected = np.concatenate((sensors["robot0_eef_pos"],
                                   quaternion_to_axis_angle(sensors["robot0_eef_quat"]),
                                   sensors["robot0_gripper_qpos"]))
        assert obs.shape == (8,) and obs.dtype == np.float32
        np.testing.assert_allclose(obs, expected, atol=1e-6)
        # Compare manual qpos edits at the same forward-kinematics phase.
        # mj_step's cached body/site transforms precede the final integration.
        native.sim.forward()
        obs = env.observation(None)
        joint = native.objects_dict["akita_black_bowl_1"].joints[0]
        qpos = native.sim.data.get_joint_qpos(joint).copy()
        qpos[:3] += [0.1, 0.05, 0.1]
        native.sim.data.set_joint_qpos(joint, qpos)
        native.sim.data.set_joint_qpos("wooden_cabinet_1_top_level", -0.05)
        native.robots[0].gripper.current_action[:] = 0.7
        native.sim.forward()
        np.testing.assert_array_equal(env.observation(None), obs)
        # Observable robot motion must still change the representation.
        native.sim.data.qpos[native.robots[0]._ref_gripper_joint_pos_indexes[0]] += 0.005
        native.sim.forward()
        assert env.observation(None)[6] == pytest.approx(obs[6] + 0.005)
        trajectories = []
        for _ in range(2):
            obs, _ = env.reset(seed=17, options={"initial_state_id": 0})
            trace = [obs]
            for _ in range(20):
                obs, _, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, 1]))
                trace.append(obs)
            trajectories.append(np.asarray(trace))
        np.testing.assert_array_equal(*trajectories)
    finally:
        env.close()
