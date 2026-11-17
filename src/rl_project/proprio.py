"""Expose only the eight robot proprioceptive inputs used by OpenPI LIBERO."""

import math

import gymnasium as gym
import numpy as np


def quaternion_to_axis_angle(quaternion):
    """Convert xyzw quaternion using the OpenPI LIBERO example's convention."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    w = float(np.clip(quaternion[3], -1.0, 1.0))
    denominator = math.sqrt(1.0 - w * w)
    if math.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float64)
    return quaternion[:3] * (2.0 * math.acos(w)) / denominator


class ProprioObservation(gym.ObservationWrapper):
    """Replace privileged observations with eef xyz, axis-angle and finger qpos.

    Both actor and critic receive this same eight-dimensional vector. No
    image, object/goal position, simulator velocity, previous action, hidden
    gripper command, task ID, or episode clock is included. The underlying
    environment may retain privileged diagnostics in info for offline analysis.
    """

    def __init__(self, env):
        """Declare the policy observation independently of simulator state size."""
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)

    def observation(self, observation):
        """Read robot sensors with the same frames and quaternion source as robosuite."""
        native = self.unwrapped.native
        robot = native.robots[0]
        data = native.sim.data
        position = data.site_xpos[robot.eef_site_id]
        # robosuite robot0_eef_quat uses the eef BODY quaternion, not site rotation.
        wxyz = data.get_body_xquat(robot.robot_model.eef_name)
        axis_angle = quaternion_to_axis_angle(wxyz[[1, 2, 3, 0]])
        fingers = data.qpos[robot._ref_gripper_joint_pos_indexes]
        return np.concatenate((position, axis_angle, fingers)).astype(np.float32)
