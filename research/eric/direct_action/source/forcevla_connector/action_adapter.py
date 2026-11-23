"""Pure pose-action conversions for ForceVLA and robosuite OSC controllers."""

from __future__ import annotations

from typing import Any

import numpy as np


def _vector(value: Any, size: int, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size != size:
        raise ValueError(f"{name} must have {size} elements, got shape {np.asarray(value).shape}")
    return vector


def action_from_policy_output(policy_action: Any) -> np.ndarray:
    """Extract one finite 7D action without importing a simulator runtime."""
    if isinstance(policy_action, dict):
        if "actions" not in policy_action:
            raise KeyError("policy_action dict must contain 'actions'")
        policy_action = policy_action["actions"]

    action = np.asarray(policy_action, dtype=np.float32).reshape(-1)
    if action.size < 7:
        raise ValueError(f"Expected at least 7 action dims, got {action.size}")
    result = action[:7].copy()
    if not np.isfinite(result).all():
        raise ValueError("Policy action must contain only finite values")
    return result


def wrap_rpy(rpy: Any) -> np.ndarray:
    """Wrap roll, pitch and yaw independently to ``[-pi, pi)``."""
    angles = _vector(rpy, 3, "rpy")
    return ((angles + np.pi) % (2 * np.pi) - np.pi).astype(np.float32)


def rpy_to_matrix(rpy: Any) -> np.ndarray:
    """Convert static-axis XYZ roll/pitch/yaw to a rotation matrix."""
    roll, pitch, yaw = _vector(rpy, 3, "rpy")
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation matrix must have shape (3, 3), got {matrix.shape}")

    horizontal = np.hypot(matrix[0, 0], matrix[1, 0])
    if horizontal > 1e-8:
        roll = np.arctan2(matrix[2, 1], matrix[2, 2])
        pitch = np.arctan2(-matrix[2, 0], horizontal)
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    else:
        # At gimbal lock choose yaw=0; the represented rotation is still exact.
        roll = np.arctan2(-matrix[1, 2], matrix[1, 1])
        pitch = np.arctan2(-matrix[2, 0], horizontal)
        yaw = 0.0
    return wrap_rpy([roll, pitch, yaw])


def _rotvec_to_matrix(rotvec: Any) -> np.ndarray:
    rotvec = _vector(rotvec, 3, "rotation delta")
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)

    x, y, z = rotvec / angle
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to the shortest axis-angle rotation vector."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation matrix must have shape (3, 3), got {matrix.shape}")

    # Rotation matrix -> wxyz quaternion. Select the largest diagonal branch
    # so exact pi rotations (whose skew-symmetric part is zero) remain stable.
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quat = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]))
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = 2.0 * np.sqrt(max(0.0, 1.0 - matrix[0, 0] + matrix[1, 1] - matrix[2, 2]))
        quat = np.array(
            [
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
            ]
        )
    else:
        scale = 2.0 * np.sqrt(max(0.0, 1.0 - matrix[0, 0] - matrix[1, 1] + matrix[2, 2]))
        quat = np.array(
            [
                (matrix[1, 0] - matrix[0, 1]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
            ]
        )
    quat /= np.linalg.norm(quat)
    if quat[0] < 0.0:
        quat = -quat

    vector_norm = float(np.linalg.norm(quat[1:]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arctan2(vector_norm, quat[0])
    return quat[1:] / vector_norm * angle


def absolute_rpy_action_to_osc_delta(
    current_xyz: Any,
    current_rpy: Any,
    absolute_action: Any,
) -> np.ndarray:
    """Convert ``[target_xyz, target_rpy, gripper]`` to an OSC delta action.

    The rotational delta is a world/base-frame axis-angle vector satisfying
    ``R_target = Exp(delta_rotvec) @ R_current``, matching robosuite OSC's
    pre-multiplied delta update. Controller scaling and safety clipping are
    intentionally outside this pure conversion.
    """
    current_xyz = _vector(current_xyz, 3, "current_xyz")
    current_rotation = rpy_to_matrix(current_rpy)
    absolute_action = _vector(absolute_action, 7, "absolute_action")

    target_rotation = rpy_to_matrix(absolute_action[3:6])
    rotation_delta = target_rotation @ current_rotation.T

    delta_action = np.empty(7, dtype=np.float32)
    delta_action[:3] = absolute_action[:3] - current_xyz
    delta_action[3:6] = _matrix_to_rotvec(rotation_delta)
    delta_action[6] = absolute_action[6]
    return delta_action


def osc_delta_to_absolute_rpy_action(
    current_xyz: Any,
    current_rpy: Any,
    osc_delta: Any,
) -> np.ndarray:
    """Invert :func:`absolute_rpy_action_to_osc_delta` before controller scaling."""
    current_xyz = _vector(current_xyz, 3, "current_xyz")
    current_rotation = rpy_to_matrix(current_rpy)
    osc_delta = _vector(osc_delta, 7, "osc_delta")

    target_rotation = _rotvec_to_matrix(osc_delta[3:6]) @ current_rotation
    absolute_action = np.empty(7, dtype=np.float32)
    absolute_action[:3] = current_xyz + osc_delta[:3]
    absolute_action[3:6] = _matrix_to_rpy(target_rotation)
    absolute_action[6] = osc_delta[6]
    return absolute_action
