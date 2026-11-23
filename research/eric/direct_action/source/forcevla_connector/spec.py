"""Versioned geometry and task-frame metrics for connector insertion.

All dimensions are SI units.  The socket frame origin is the centre of the
mouth, +Z points out of the socket, and insertion proceeds along -Z.  The
connector's local +Z axis points from the gripper into the socket.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConnectorSpec:
    """Nominal connector geometry plus explicit manufacturing tolerances."""

    version: str = "hidden_contact_stop_v1.5"
    mouth_x: float = 0.034
    mouth_y: float = 0.042
    plug_x: float = 0.016
    plug_y: float = 0.024
    plug_length: float = 0.070
    tip_from_eef: float = 0.110
    cavity_depth: float = 0.075
    guide_depth: float = 0.002
    mask_socket_interior: bool = True
    minimum_insertion_depth: float = 0.030
    soft_pad_height_min: float = 0.008
    soft_pad_height_max: float = 0.018
    soft_pad_target_compression: float = 0.0008
    soft_pad_compression_tolerance: float = 0.0006
    soft_pad_max_compression: float = 0.006
    plug_size_tolerance: float = 0.00015
    mouth_size_tolerance: float = 0.00015
    min_design_clearance_per_side: float = 0.0025
    success_lateral_tolerance: float = 0.007
    success_angle_deg: float = 10.0
    success_dwell_steps: int = 10
    contact_stop_hold_seconds: float = 0.5
    contact_stop_speed_m_s: float = 0.003
    contact_stop_max_compression: float = 0.003
    contact_stop_wall_force_n: float = 0.2
    safe_force_norm: float = 20.0
    safe_torque_norm: float = 1.0

    @property
    def nominal_clearance_per_side(self) -> np.ndarray:
        return 0.5 * np.array(
            [self.mouth_x - self.plug_x, self.mouth_y - self.plug_y],
            dtype=np.float64,
        )

    @property
    def worst_case_clearance_per_side(self) -> np.ndarray:
        return self.nominal_clearance_per_side - 0.5 * (self.plug_size_tolerance + self.mouth_size_tolerance)

    def validate(self) -> None:
        if min(self.mouth_x, self.mouth_y, self.plug_x, self.plug_y) <= 0:
            raise ValueError("Connector dimensions must be positive")
        if self.minimum_insertion_depth <= 0 or self.minimum_insertion_depth >= self.cavity_depth:
            raise ValueError("minimum_insertion_depth must be inside the socket cavity")
        if not 0 < self.soft_pad_height_min <= self.soft_pad_height_max < self.cavity_depth:
            raise ValueError("soft-pad height range must fit inside the socket cavity")
        if not 0 < self.soft_pad_target_compression < self.soft_pad_max_compression:
            raise ValueError("soft-pad target compression must be positive and below the maximum")
        if not 0 < self.soft_pad_compression_tolerance < self.soft_pad_target_compression:
            raise ValueError("soft-pad compression tolerance must be positive and below the target")
        stop_values = (
            self.contact_stop_hold_seconds,
            self.contact_stop_speed_m_s,
            self.contact_stop_max_compression,
            self.contact_stop_wall_force_n,
        )
        if not all(math.isfinite(v) and v > 0 for v in stop_values):
            raise ValueError("Contact-stop limits must be finite and positive")
        if (
            not self.soft_pad_target_compression + self.soft_pad_compression_tolerance
            < self.contact_stop_max_compression
            <= self.soft_pad_max_compression
        ):
            raise ValueError("Local compression cap must exceed the light-contact band and fit the pad travel")
        if np.any(self.worst_case_clearance_per_side < self.min_design_clearance_per_side):
            raise ValueError(
                "Worst-case connector clearance is below the design minimum: "
                f"{self.worst_case_clearance_per_side.tolist()}"
            )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["nominal_clearance_per_side"] = self.nominal_clearance_per_side.tolist()
        result["worst_case_clearance_per_side"] = self.worst_case_clearance_per_side.tolist()
        return result


DEFAULT_CONNECTOR_SPEC = ConnectorSpec()


@dataclass(frozen=True)
class FixturePose:
    """Socket mouth pose in the MuJoCo world frame."""

    x: float = 0.18
    y: float = 0.0
    z: float = 0.90
    yaw: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def rotation(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def insertion_axis(self) -> np.ndarray:
        return self.rotation @ np.array([0.0, 0.0, -1.0], dtype=np.float64)


DEFAULT_FIXTURE_POSE = FixturePose()


@dataclass(frozen=True)
class InsertionMetrics:
    depth: float
    lateral_x: float
    lateral_y: float
    lateral_norm: float
    angle_deg: float
    geometry_success: bool
    soft_pad_rest_surface_depth: float
    soft_pad_surface_depth: float
    soft_pad_compression: float
    soft_pad_compression_fraction: float
    soft_pad_contact: bool
    task_success: bool

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def desired_plug_rotation(socket_rotation: np.ndarray) -> np.ndarray:
    """Return plug orientation whose local +Z follows socket insertion -Z.

    The Panda's nominal insertion pose maps plug local X to socket +Y and plug
    local Y to socket +X.  This is a proper rotation (determinant +1).
    """
    nominal = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    )
    return np.asarray(socket_rotation, dtype=np.float64) @ nominal


def so3_angle_deg(actual: np.ndarray, desired: np.ndarray) -> float:
    """Geodesic SO(3) angle in degrees, numerically safe near 0 and pi."""
    relative = np.asarray(desired, dtype=np.float64).T @ np.asarray(actual, dtype=np.float64)
    cosine = np.clip(0.5 * (np.trace(relative) - 1.0), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def compute_insertion_metrics(
    *,
    plug_tip_world: np.ndarray,
    plug_rotation_world: np.ndarray,
    socket_mouth_world: np.ndarray,
    socket_rotation_world: np.ndarray,
    soft_pad_rest_surface_depth: float | None = None,
    soft_pad_surface_depth: float | None = None,
    soft_pad_contact: bool = False,
    soft_pad_maximum_compression: float | None = None,
    spec: ConnectorSpec = DEFAULT_CONNECTOR_SPEC,
) -> InsertionMetrics:
    """Measure alignment and force-probing completion in the socket frame."""
    spec.validate()
    socket_rotation_world = np.asarray(socket_rotation_world, dtype=np.float64).reshape(3, 3)
    relative = socket_rotation_world.T @ (
        np.asarray(plug_tip_world, dtype=np.float64).reshape(3)
        - np.asarray(socket_mouth_world, dtype=np.float64).reshape(3)
    )
    depth = float(-relative[2])
    lateral_x, lateral_y = float(relative[0]), float(relative[1])
    lateral_norm = float(np.linalg.norm(relative[:2]))
    angle_deg = so3_angle_deg(
        np.asarray(plug_rotation_world, dtype=np.float64).reshape(3, 3),
        desired_plug_rotation(socket_rotation_world),
    )
    lateral_ok = max(abs(lateral_x), abs(lateral_y)) <= spec.success_lateral_tolerance
    geometry_success = bool(
        depth >= spec.minimum_insertion_depth
        and lateral_ok
        and angle_deg <= spec.success_angle_deg
        and depth < spec.cavity_depth
    )
    if soft_pad_rest_surface_depth is None:
        soft_pad_rest_surface_depth = spec.cavity_depth - 0.5 * (spec.soft_pad_height_min + spec.soft_pad_height_max)
    if soft_pad_surface_depth is None:
        soft_pad_surface_depth = soft_pad_rest_surface_depth
    rest_surface_depth = float(soft_pad_rest_surface_depth)
    surface_depth = float(soft_pad_surface_depth)
    if not np.isfinite((rest_surface_depth, surface_depth)).all():
        raise ValueError("soft-pad surface depths must be finite")
    compression = max(0.0, surface_depth - rest_surface_depth)
    pad_height = spec.cavity_depth - rest_surface_depth
    if not spec.soft_pad_height_min - 1e-9 <= pad_height <= spec.soft_pad_height_max + 1e-9:
        raise ValueError("soft-pad rest surface implies a height outside the declared range")
    compression_fraction = compression / max(pad_height, 1e-9)
    local_compression = compression if soft_pad_maximum_compression is None else soft_pad_maximum_compression
    compression_error = abs(local_compression - spec.soft_pad_target_compression)
    task_success = bool(
        geometry_success
        and soft_pad_contact
        and compression_error <= spec.soft_pad_compression_tolerance
        and local_compression <= spec.contact_stop_max_compression
    )
    return InsertionMetrics(
        depth=depth,
        lateral_x=lateral_x,
        lateral_y=lateral_y,
        lateral_norm=lateral_norm,
        angle_deg=angle_deg,
        geometry_success=geometry_success,
        soft_pad_rest_surface_depth=rest_surface_depth,
        soft_pad_surface_depth=surface_depth,
        soft_pad_compression=compression,
        soft_pad_compression_fraction=compression_fraction,
        soft_pad_contact=bool(soft_pad_contact),
        task_success=task_success,
    )


def sample_fixture_pose(
    seed: int,
    *,
    xy_range: float = 0.003,
    yaw_range_deg: float = 2.0,
    nominal: FixturePose = DEFAULT_FIXTURE_POSE,
) -> FixturePose:
    """Deterministically sample a held-out fixture pose for one episode."""
    rng = np.random.default_rng(seed)
    dx, dy = rng.uniform(-xy_range, xy_range, size=2)
    dyaw = math.radians(float(rng.uniform(-yaw_range_deg, yaw_range_deg)))
    return FixturePose(nominal.x + dx, nominal.y + dy, nominal.z, nominal.yaw + dyaw)


def sample_soft_pad_height(
    seed: int,
    *,
    spec: ConnectorSpec = DEFAULT_CONNECTOR_SPEC,
) -> float:
    """Sample the hidden pad height reproducibly from the geometry seed."""

    spec.validate()
    rng = np.random.default_rng(seed)
    return float(rng.uniform(spec.soft_pad_height_min, spec.soft_pad_height_max))
