"""Complete, frame-explicit MuJoCo force telemetry for connector insertion.

The simulator runs at 500 Hz while policies and teleoperation normally run at
20 Hz.  This module owns the immutable snapshots captured after each MuJoCo
physics step, their static model layout, contact-force conversion, gripper
diagnostics, and an optional chunked HDF5 sink.

Raw MuJoCo values are kept as float64.  No field called ``force`` silently
mixes frames or units: wrist wrenches name their frame, generalized-force units
are declared per DOF, and contact wrenches state which geom receives them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import is_dataclass
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

try:  # Optional so headless collection works without persistence dependencies.
    import h5py
except ImportError:  # pragma: no cover - exercised by a monkeypatched unit test
    h5py = None


TELEMETRY_SCHEMA_ID = "forcevla-connector-telemetry"
TELEMETRY_SCHEMA_VERSION = "1.2.0"
WRENCH_ORDER = ("force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z")
WRENCH_UNITS = ("N", "N", "N", "N m", "N m", "N m")

QFRC_FIELDS = (
    "qfrc_actuator",
    "qfrc_constraint",
    "qfrc_bias",
    "qfrc_passive",
    "qfrc_applied",
    "qfrc_smooth",
    "qfrc_spring",
    "qfrc_damper",
    "qfrc_gravcomp",
    "qfrc_fluid",
)
CORE_QFRC_FIELDS = QFRC_FIELDS[:6]


def _name_or_fallback(name: str | None, prefix: str, index: int) -> str:
    return name or f"{prefix}_{index}"


def _enum_name(enum_type: Any, value: Any) -> str:
    try:
        return str(enum_type(int(value)).name)
    except (TypeError, ValueError):
        return str(int(value))


def _joint_role(name: str) -> str:
    lowered = name.lower()
    if "soft_pad" in lowered:
        return "soft_pad"
    if "connector" in lowered or "plug" in lowered:
        return "plug"
    if "finger" in lowered:
        return "finger"
    if lowered.startswith("robot0_joint"):
        return "arm"
    return "other"


def _body_role(name: str) -> str:
    lowered = name.lower()
    if name == "world":
        return "world"
    if "soft_pad" in lowered:
        return "soft_pad"
    if "connector" in lowered:
        return "plug"
    if "socket" in lowered:
        return "socket"
    if "leftfinger" in lowered or "finger_joint1" in lowered:
        return "finger_left"
    if "rightfinger" in lowered or "finger_joint2" in lowered:
        return "finger_right"
    if any(token in lowered for token in ("gripper", "_hand", "_eef")):
        return "gripper"
    if lowered.startswith(("robot0_link", "robot0_base")):
        return "robot"
    if any(token in lowered for token in ("table", "floor", "wall")):
        return "table"
    if any(token in lowered for token in ("object", "cube", "nut", "workpiece")):
        return "object"
    return "other"


def _geom_role(name: str, body_role: str) -> str:
    lowered = name.lower()
    if "finger1" in lowered or "finger_joint1" in lowered or body_role == "finger_left":
        return "finger_left"
    if "finger2" in lowered or "finger_joint2" in lowered or body_role == "finger_right":
        return "finger_right"
    if body_role == "soft_pad":
        return "soft_pad"
    if body_role == "plug":
        return "plug"
    if "socket" in lowered or body_role == "socket":
        return "socket"
    if any(token in lowered for token in ("table", "floor")) or body_role == "table":
        return "table"
    if body_role == "gripper":
        return "gripper"
    if body_role == "robot":
        return "robot"
    return "other"


def _contact_category(role1: str, role2: str) -> str:
    roles = frozenset((role1, role2))
    if roles == {"plug", "soft_pad"}:
        return "plug_soft_pad"
    if roles == {"plug", "socket"}:
        return "plug_socket"
    if "socket" in roles and roles & {"finger_left", "finger_right"}:
        return "finger_socket"
    if roles == {"gripper", "socket"}:
        return "gripper_socket"
    if roles == {"plug", "table"}:
        return "plug_table"
    if "plug" in roles and roles & {"finger_left", "finger_right"}:
        return "finger_plug"
    if roles & {"finger_left", "finger_right"} and "other" in roles:
        return "finger_object"
    return "other"


@dataclass(frozen=True)
class DofLayout:
    index: int
    name: str
    joint_id: int
    joint_name: str
    joint_type: str
    position_unit: str
    velocity_unit: str
    acceleration_unit: str
    generalized_force_unit: str
    role: str

    @property
    def unit(self) -> str:
        """Backward-compatible shorthand for the generalized-force unit."""
        return self.generalized_force_unit


@dataclass(frozen=True)
class QposLayout:
    index: int
    name: str
    joint_id: int
    joint_name: str
    joint_type: str
    unit: str
    role: str


@dataclass(frozen=True)
class ActuatorLayout:
    index: int
    name: str
    target_joint_id: int
    target_dof_id: int
    transmission: str
    role: str
    ctrl_unit: str
    force_unit: str
    gear: tuple[float, ...]
    ctrl_range: tuple[float, float]
    force_range: tuple[float, float]


@dataclass(frozen=True)
class SensorLayout:
    index: int
    name: str
    sensor_type: str
    address: int
    dimension: int
    object_type: str
    object_id: int
    object_name: str
    frame: str
    units: tuple[str, ...]
    role: str


@dataclass(frozen=True)
class NamedRole:
    index: int
    name: str
    role: str


@dataclass(frozen=True)
class TelemetryLayout:
    """Static names, dimensions, units, frames, and semantic roles."""

    nq: int
    nv: int
    nu: int
    nsensordata: int
    nbody: int
    ntendon: int
    nflex: int
    timestep_s: float
    qpos_coordinates: tuple[QposLayout, ...]
    dofs: tuple[DofLayout, ...]
    actuators: tuple[ActuatorLayout, ...]
    sensors: tuple[SensorLayout, ...]
    bodies: tuple[NamedRole, ...]
    geoms: tuple[NamedRole, ...]
    tendons: tuple[NamedRole, ...]
    flexes: tuple[NamedRole, ...]
    ft_site_id: int
    ft_site_name: str
    finger_joint_ids: tuple[int, int]
    finger_dof_ids: tuple[int, int]
    finger_actuator_ids: tuple[int, int]
    finger_closing_signs: tuple[float, float]
    finger_geom_ids: tuple[tuple[int, ...], tuple[int, ...]]
    available_qfrc_fields: tuple[str, ...]
    tendon_force_available: bool

    @property
    def dof_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.dofs)

    @property
    def qpos_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.qpos_coordinates)

    @property
    def qpos_units(self) -> tuple[str, ...]:
        return tuple(item.unit for item in self.qpos_coordinates)

    @property
    def qpos_roles(self) -> tuple[str, ...]:
        return tuple(item.role for item in self.qpos_coordinates)

    @property
    def dof_units(self) -> tuple[str, ...]:
        return tuple(item.generalized_force_unit for item in self.dofs)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.actuators)

    def to_metadata(self) -> dict[str, Any]:
        sensor_names = tuple(
            f"{sensor.name}/{axis if sensor.dimension == 3 else component}"
            for sensor in self.sensors
            for component, axis in enumerate(("x", "y", "z")[: sensor.dimension])
        )
        sensor_units = tuple(unit for sensor in self.sensors for unit in sensor.units)
        sensor_roles = tuple(sensor.role for sensor in self.sensors for _ in range(sensor.dimension))
        sensor_frames = tuple(sensor.frame for sensor in self.sensors for _ in range(sensor.dimension))
        dof_roles = tuple(item.role for item in self.dofs)
        actuator_roles = tuple(item.role for item in self.actuators)
        body_names = tuple(item.name for item in self.bodies)
        body_roles = tuple(item.role for item in self.bodies)
        velocity_units = tuple(item.velocity_unit for item in self.dofs)
        acceleration_units = tuple(item.acceleration_unit for item in self.dofs)
        actuator_ctrl_units = tuple(item.ctrl_unit for item in self.actuators)
        actuator_force_units = tuple(item.force_unit for item in self.actuators)
        actuator_length_units = tuple(
            self.dofs[item.target_dof_id].position_unit if item.target_dof_id >= 0 else "unknown"
            for item in self.actuators
        )
        actuator_velocity_units = tuple(
            self.dofs[item.target_dof_id].velocity_unit if item.target_dof_id >= 0 else "unknown"
            for item in self.actuators
        )
        physics_fields: dict[str, dict[str, Any]] = {
            "time_s": {"names": ("simulation_time",), "units": ("s",), "frame": "simulation clock", "role": "index"},
            "control_index": {"names": ("control_index",), "units": ("1",), "frame": "none", "role": "index"},
            "substep_index": {"names": ("substep_index",), "units": ("1",), "frame": "none", "role": "index"},
            "sensordata": {
                "names": sensor_names,
                "units": sensor_units,
                "frame": sensor_frames,
                "role": sensor_roles,
            },
            "wrist_wrench_raw_local": {
                "names": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "frame": f"site:{self.ft_site_name}",
                "role": "raw wrist force/torque sensor",
            },
            "wrist_wrench_raw_world": {
                "names": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "frame": "MuJoCo world; origin at F/T site",
                "role": "raw wrist force/torque sensor",
            },
            "ft_site_position_world": {
                "names": ("x", "y", "z"),
                "units": ("m", "m", "m"),
                "frame": "MuJoCo world",
                "role": "wrist sensor pose",
            },
            "ft_site_rotation_world": {
                "names": {"rows": ("world_x", "world_y", "world_z"), "columns": ("site_x", "site_y", "site_z")},
                "units": "dimensionless",
                "frame": "site-to-world rotation matrix",
                "role": "wrist sensor pose",
            },
            "qpos": {
                "names": self.qpos_names,
                "units": self.qpos_units,
                "frame": "generalized coordinates",
                "role": self.qpos_roles,
            },
            "qvel": {
                "names": self.dof_names,
                "units": velocity_units,
                "frame": "generalized coordinates",
                "role": dof_roles,
            },
            "qacc": {
                "names": self.dof_names,
                "units": acceleration_units,
                "frame": "generalized coordinates",
                "role": dof_roles,
            },
            "ctrl": {
                "names": self.actuator_names,
                "units": actuator_ctrl_units,
                "frame": "actuation space",
                "role": actuator_roles,
            },
            "actuator_force": {
                "names": self.actuator_names,
                "units": actuator_force_units,
                "frame": "actuation space before transmission gear",
                "role": actuator_roles,
            },
            "actuator_length": {
                "names": self.actuator_names,
                "units": actuator_length_units,
                "frame": "actuation transmission space",
                "role": actuator_roles,
            },
            "actuator_velocity": {
                "names": self.actuator_names,
                "units": actuator_velocity_units,
                "frame": "actuation transmission space",
                "role": actuator_roles,
            },
            "actuator_moment": {
                "names": {"rows": self.actuator_names, "columns": self.dof_names},
                "units": "transmission-dependent generalized-coordinate moment arms",
                "frame": "dense actuator-to-generalized-force mapping",
                "role": "qfrc_actuator = actuator_moment.T @ actuator_force",
            },
            "xfrc_applied": {
                "names": {"rows": body_names, "columns": WRENCH_ORDER},
                "units": ("N", "N", "N", "N m", "N m", "N m"),
                "frame": "MuJoCo world; wrench applied at each body COM; force then torque",
                "role": body_roles,
            },
            "cfrc_int": {
                "names": {
                    "rows": body_names,
                    "columns": ("torque_x", "torque_y", "torque_z", "force_x", "force_y", "force_z"),
                },
                "units": ("N m", "N m", "N m", "N", "N", "N"),
                "frame": "world-oriented spatial wrench about each body COM; torque then force",
                "role": body_roles,
            },
            "cfrc_ext": {
                "names": {
                    "rows": body_names,
                    "columns": ("torque_x", "torque_y", "torque_z", "force_x", "force_y", "force_z"),
                },
                "units": ("N m", "N m", "N m", "N", "N", "N"),
                "frame": "world-oriented spatial wrench about each body COM; torque then force",
                "role": body_roles,
            },
            "ncon": {"names": ("contact_count",), "units": ("1",), "frame": "none", "role": "contact"},
            "finger_actuator_force": {
                "names": ("left", "right"),
                "units": ("N", "N"),
                "frame": "raw finger actuator space",
                "role": "finger force",
            },
            "finger_qfrc_actuator": {
                "names": ("left", "right"),
                "units": ("N", "N"),
                "frame": "finger generalized coordinates",
                "role": "finger force",
            },
            "finger_qfrc_constraint": {
                "names": ("left", "right"),
                "units": ("N", "N"),
                "frame": "finger generalized coordinates",
                "role": "finger force",
            },
            "finger_contact_force_world": {
                "names": {"rows": ("left", "right"), "columns": ("force_x", "force_y", "force_z")},
                "units": ("N", "N", "N"),
                "frame": "MuJoCo world",
                "role": "net force on each finger from active contacts",
            },
            "finger_inward_contact_force": {
                "names": ("left", "right"),
                "units": ("N", "N"),
                "frame": "positive closing axis of each finger joint",
                "role": "grip-force candidate",
            },
            "bilateral_grip_force": {
                "names": ("bilateral_grip",),
                "units": ("N",),
                "frame": "finger closing axes",
                "role": "valid only when bilateral_grip_valid is true",
            },
            "bilateral_grip_valid": {
                "names": ("bilateral_grip_valid",),
                "units": ("bool",),
                "frame": "none",
                "role": "validity mask",
            },
            "soft_pad_height": {
                "names": ("height",),
                "units": ("m",),
                "frame": "socket",
                "role": "episode-randomized undeformed pad height",
            },
            "soft_pad_rest_surface_depth": {
                "names": ("rest_surface_depth",),
                "units": ("m",),
                "frame": "socket; positive into cavity",
                "role": "undeformed pad surface truth",
            },
            "soft_pad_surface_depth": {
                "names": ("surface_depth",),
                "units": ("m",),
                "frame": "socket; positive into cavity",
                "role": "current mean pad surface truth",
            },
            "soft_pad_compression": {
                "names": ("mean_compression",),
                "units": ("m",),
                "frame": "socket insertion axis",
                "role": "mean pad-cell deformation truth",
            },
            "soft_pad_maximum_compression": {
                "names": ("maximum_compression",),
                "units": ("m",),
                "frame": "socket insertion axis",
                "role": "maximum pad-cell deformation truth",
            },
            "soft_pad_compression_fraction": {
                "names": ("compression_fraction",),
                "units": ("1",),
                "frame": "none",
                "role": "mean deformation divided by undeformed height",
            },
            "soft_pad_compression_rate": {
                "names": ("compression_rate",),
                "units": ("m/s",),
                "frame": "socket insertion axis",
                "role": "mean pad-cell deformation rate",
            },
            "soft_pad_contact": {
                "names": ("plug_contact",),
                "units": ("bool",),
                "frame": "none",
                "role": "active plug-to-soft-pad-cell contact mask",
            },
            "soft_pad_contact_force_world": {
                "names": ("force_x", "force_y", "force_z"),
                "units": ("N", "N", "N"),
                "frame": "MuJoCo world",
                "role": "net force received by the deformable pad from active contacts",
            },
        }
        for name in self.available_qfrc_fields:
            physics_fields[name] = {
                "names": self.dof_names,
                "units": self.dof_units,
                "frame": "generalized coordinates",
                "role": dof_roles,
            }
        if self.ntendon:
            tendon_names = tuple(item.name for item in self.tendons)
            physics_fields["ten_length"] = {
                "names": tendon_names,
                "units": ("m",) * self.ntendon,
                "frame": "tendon path space",
                "role": "tendon state",
            }
            physics_fields["ten_velocity"] = {
                "names": tendon_names,
                "units": ("m/s",) * self.ntendon,
                "frame": "tendon path space",
                "role": "tendon state",
            }
            if self.tendon_force_available:
                physics_fields["ten_force"] = {
                    "names": tendon_names,
                    "units": ("N",) * self.ntendon,
                    "frame": "tendon path space",
                    "role": "raw tendon force",
                }
        field_shapes: dict[str, tuple[int, ...]] = {
            "time_s": (),
            "control_index": (),
            "substep_index": (),
            "sensordata": (self.nsensordata,),
            "wrist_wrench_raw_local": (6,),
            "wrist_wrench_raw_world": (6,),
            "ft_site_position_world": (3,),
            "ft_site_rotation_world": (3, 3),
            "qpos": (self.nq,),
            "qvel": (self.nv,),
            "qacc": (self.nv,),
            "ctrl": (self.nu,),
            "actuator_force": (self.nu,),
            "actuator_length": (self.nu,),
            "actuator_velocity": (self.nu,),
            "actuator_moment": (self.nu, self.nv),
            "xfrc_applied": (self.nbody, 6),
            "cfrc_int": (self.nbody, 6),
            "cfrc_ext": (self.nbody, 6),
            "ncon": (),
            "finger_actuator_force": (2,),
            "finger_qfrc_actuator": (2,),
            "finger_qfrc_constraint": (2,),
            "finger_contact_force_world": (2, 3),
            "finger_inward_contact_force": (2,),
            "bilateral_grip_force": (),
            "bilateral_grip_valid": (),
            "soft_pad_height": (),
            "soft_pad_rest_surface_depth": (),
            "soft_pad_surface_depth": (),
            "soft_pad_compression": (),
            "soft_pad_maximum_compression": (),
            "soft_pad_compression_fraction": (),
            "soft_pad_compression_rate": (),
            "soft_pad_contact": (),
            "soft_pad_contact_force_world": (3,),
            **dict.fromkeys(self.available_qfrc_fields, (self.nv,)),
        }
        if self.ntendon:
            field_shapes.update(
                ten_length=(self.ntendon,),
                ten_velocity=(self.ntendon,),
            )
            if self.tendon_force_available:
                field_shapes["ten_force"] = (self.ntendon,)
        for name, descriptor in physics_fields.items():
            descriptor["shape"] = field_shapes[name]

        contact_fields: dict[str, dict[str, Any]] = {
            "time_s": {"shape": (), "units": "s", "frame": "simulation clock", "role": "index"},
            "dt_s": {"shape": (), "units": "s", "frame": "simulation clock", "role": "integration interval"},
            "control_index": {"shape": (), "units": "1", "frame": "none", "role": "index"},
            "physics_substep_index": {"shape": (), "units": "1", "frame": "none", "role": "index"},
            "contact_index": {"shape": (), "units": "1", "frame": "none", "role": "MjData contact index"},
            "active": {"shape": (), "units": "bool", "frame": "none", "role": "constraint active mask"},
            "exclude": {"shape": (), "units": "1", "frame": "none", "role": "MuJoCo exclusion code"},
            "efc_address": {"shape": (), "units": "1", "frame": "none", "role": "constraint row address"},
            "condim": {"shape": (), "units": "1", "frame": "none", "role": "contact dimensionality"},
            "geom1_id": {"shape": (), "units": "1", "frame": "none", "role": "geom identity"},
            "geom2_id": {"shape": (), "units": "1", "frame": "none", "role": "geom identity"},
            "flex1_id": {"shape": (), "units": "1", "frame": "none", "role": "flex identity or -1"},
            "flex2_id": {"shape": (), "units": "1", "frame": "none", "role": "flex identity or -1"},
            "element1_id": {"shape": (), "units": "1", "frame": "none", "role": "flex element or -1"},
            "element2_id": {"shape": (), "units": "1", "frame": "none", "role": "flex element or -1"},
            "vertex1_id": {"shape": (), "units": "1", "frame": "none", "role": "flex vertex or -1"},
            "vertex2_id": {"shape": (), "units": "1", "frame": "none", "role": "flex vertex or -1"},
            "geom1_name": {"shape": (), "units": "string", "frame": "none", "role": "geom identity"},
            "geom2_name": {"shape": (), "units": "string", "frame": "none", "role": "geom identity"},
            "flex1_name": {"shape": (), "units": "string", "frame": "none", "role": "flex identity"},
            "flex2_name": {"shape": (), "units": "string", "frame": "none", "role": "flex identity"},
            "body1_id": {"shape": (), "units": "1", "frame": "none", "role": "body identity"},
            "body2_id": {"shape": (), "units": "1", "frame": "none", "role": "body identity"},
            "body1_name": {"shape": (), "units": "string", "frame": "none", "role": "body identity"},
            "body2_name": {"shape": (), "units": "string", "frame": "none", "role": "body identity"},
            "geom1_role": {"shape": (), "units": "string", "frame": "none", "role": "semantic label"},
            "geom2_role": {"shape": (), "units": "string", "frame": "none", "role": "semantic label"},
            "body1_role": {"shape": (), "units": "string", "frame": "none", "role": "semantic label"},
            "body2_role": {"shape": (), "units": "string", "frame": "none", "role": "semantic label"},
            "category": {"shape": (), "units": "string", "frame": "none", "role": "contact category"},
            "position_world": {"shape": (3,), "units": ("m",) * 3, "frame": "MuJoCo world", "role": "contact point"},
            "frame_world_rows": {
                "shape": (3, 3),
                "units": "dimensionless",
                "frame": "contact axes expressed in world coordinates and stored as rows",
                "role": "contact-to-world rotation",
            },
            "distance_m": {"shape": (), "units": "m", "frame": "contact normal", "role": "signed geom distance"},
            "friction": {
                "shape": (5,),
                "names": ("tangent_1", "tangent_2", "torsional", "rolling_1", "rolling_2"),
                "units": ("1",) * 5,
                "frame": "contact frame",
                "role": "friction coefficients",
            },
            "wrench_on_geom2_contact": {
                "shape": (6,),
                "names": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "frame": "contact frame; moment about contact point",
                "role": "wrench received by geom2",
            },
            "wrench_on_geom2_world": {
                "shape": (6,),
                "names": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "frame": "MuJoCo world; moment about contact point",
                "role": "wrench received by geom2",
            },
            "wrench_on_geom1_world": {
                "shape": (6,),
                "names": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "frame": "MuJoCo world; moment about contact point",
                "role": "equal-and-opposite wrench received by geom1",
            },
            "impulse_on_geom2_world": {
                "shape": (6,),
                "names": WRENCH_ORDER,
                "units": ("N s", "N s", "N s", "N m s", "N m s", "N m s"),
                "frame": "MuJoCo world; angular impulse about contact point",
                "role": "rectangular dt integral of geom2 wrench",
            },
        }
        return {
            "schema_id": TELEMETRY_SCHEMA_ID,
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "dimensions": {
                "nq": self.nq,
                "nv": self.nv,
                "nu": self.nu,
                "nsensordata": self.nsensordata,
                "nbody": self.nbody,
                "ntendon": self.ntendon,
                "nflex": self.nflex,
            },
            "physics_timestep_s": self.timestep_s,
            "dofs": [asdict(item) for item in self.dofs],
            "qpos_coordinates": [asdict(item) for item in self.qpos_coordinates],
            "actuators": [asdict(item) for item in self.actuators],
            "sensors": [asdict(item) for item in self.sensors],
            "bodies": [asdict(item) for item in self.bodies],
            "geoms": [asdict(item) for item in self.geoms],
            "tendons": [asdict(item) for item in self.tendons],
            "flexes": [asdict(item) for item in self.flexes],
            "wrist_wrench": {
                "order": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "local_frame": self.ft_site_name,
                "world_frame": "MuJoCo world",
                "origin": self.ft_site_name,
                "sign": "interaction wrench points from the sensor child body toward its parent",
            },
            "contact_wrench": {
                "order": WRENCH_ORDER,
                "units": WRENCH_UNITS,
                "contact_frame": "mjContact.frame axes stored as rows; +X is geom1-to-geom2 normal",
                "receiver": "endpoint 2 (geom or flex); endpoint 1 receives the negative wrench",
                "world_transform": "mjContact.frame.T @ contact-frame vector",
                "impulse": "wrench multiplied by physics_timestep_s",
            },
            "contact_fields": contact_fields,
            "body_wrench": {
                "fields": ("cfrc_int", "cfrc_ext"),
                "order": ("torque_x", "torque_y", "torque_z", "force_x", "force_y", "force_z"),
                "frame": "world-oriented spatial wrench about each body COM",
                "computation": "mj_rnePostConstraint called after every mj_step before copying",
            },
            "finger": {
                "joint_ids": self.finger_joint_ids,
                "dof_ids": self.finger_dof_ids,
                "actuator_ids": self.finger_actuator_ids,
                "closing_signs": self.finger_closing_signs,
                "geom_ids": self.finger_geom_ids,
                "bilateral_grip_semantics": (
                    "minimum inward force when both finger sides contact the same independent connector body"
                ),
            },
            "available_qfrc_fields": self.available_qfrc_fields,
            "force_coverage_boundary": {
                "tendon_force_available": self.tendon_force_available,
                "tendon_note": (
                    "this compiled connector model has no tendons"
                    if self.ntendon == 0
                    else "ten_force is copied only when exposed by this MuJoCo build"
                ),
                "efc_force": (
                    "variable-length raw constraint rows are intentionally omitted; qfrc_constraint contains the "
                    "full generalized result, while the contact table preserves per-contact 6D wrenches. "
                    "Non-contact equality, limit, and friction-loss rows are therefore only represented after "
                    "projection in qfrc_constraint."
                ),
                "qfrc_inverse": (
                    "not recorded because it is an inverse-dynamics pipeline output, not a raw result of the "
                    "forward mj_step sampled here; no mj_inverse call is injected into collection"
                ),
            },
            "physics_fields": physics_fields,
        }


def _dof_units(joint_type: str, offset: int) -> tuple[str, str, str, str]:
    if joint_type == "mjJNT_SLIDE":
        return "m", "m/s", "m/s^2", "N"
    if joint_type in {"mjJNT_HINGE", "mjJNT_BALL"}:
        return "rad", "rad/s", "rad/s^2", "N m"
    if joint_type == "mjJNT_FREE":
        if offset < 3:
            return "m", "m/s", "m/s^2", "N"
        return "rad", "rad/s", "rad/s^2", "N m"
    return "unknown", "unknown", "unknown", "unknown"


def _qpos_component_layout(joint_type: str, count: int) -> tuple[tuple[str, str], ...]:
    if joint_type == "mjJNT_FREE" and count == 7:
        return (
            ("x", "m"),
            ("y", "m"),
            ("z", "m"),
            ("qw", "dimensionless"),
            ("qx", "dimensionless"),
            ("qy", "dimensionless"),
            ("qz", "dimensionless"),
        )
    if joint_type == "mjJNT_BALL" and count == 4:
        return tuple((name, "dimensionless") for name in ("qw", "qx", "qy", "qz"))
    if count == 1:
        unit = "m" if joint_type == "mjJNT_SLIDE" else "rad" if joint_type == "mjJNT_HINGE" else "unknown"
        return (("", unit),)
    return tuple((f"qpos{offset}", "unknown") for offset in range(count))


def build_telemetry_layout(env: Any) -> TelemetryLayout:
    """Inspect the compiled model once; no signal index is hard-coded."""
    model = env.sim.model
    data = env.sim.data
    raw_model = getattr(model, "_model", model)

    qpos_coordinates: list[QposLayout] = []
    for joint_id in range(model.njnt):
        joint_name = _name_or_fallback(model.joint_id2name(joint_id), "joint", joint_id)
        joint_type = _enum_name(mujoco.mjtJoint, raw_model.jnt_type[joint_id])
        start = int(raw_model.jnt_qposadr[joint_id])
        end = int(raw_model.jnt_qposadr[joint_id + 1]) if joint_id + 1 < model.njnt else int(model.nq)
        components = _qpos_component_layout(joint_type, end - start)
        role = _joint_role(joint_name)
        qpos_coordinates.extend(
            QposLayout(
                index=start + offset,
                name=joint_name if not suffix else f"{joint_name}/{suffix}",
                joint_id=joint_id,
                joint_name=joint_name,
                joint_type=joint_type,
                unit=unit,
                role=role,
            )
            for offset, (suffix, unit) in enumerate(components)
        )

    dofs: list[DofLayout] = []
    for dof_id in range(model.nv):
        joint_id = int(raw_model.dof_jntid[dof_id])
        joint_name = _name_or_fallback(model.joint_id2name(joint_id), "joint", joint_id)
        joint_type = _enum_name(mujoco.mjtJoint, raw_model.jnt_type[joint_id])
        offset = dof_id - int(raw_model.jnt_dofadr[joint_id])
        dof_name = joint_name if offset == 0 else f"{joint_name}/dof{offset}"
        position_unit, velocity_unit, acceleration_unit, generalized_force_unit = _dof_units(
            joint_type,
            offset,
        )
        dofs.append(
            DofLayout(
                index=dof_id,
                name=dof_name,
                joint_id=joint_id,
                joint_name=joint_name,
                joint_type=joint_type,
                position_unit=position_unit,
                velocity_unit=velocity_unit,
                acceleration_unit=acceleration_unit,
                generalized_force_unit=generalized_force_unit,
                role=_joint_role(joint_name),
            )
        )

    actuators: list[ActuatorLayout] = []
    for actuator_id in range(model.nu):
        name = _name_or_fallback(model.actuator_id2name(actuator_id), "actuator", actuator_id)
        transmission = _enum_name(mujoco.mjtTrn, raw_model.actuator_trntype[actuator_id])
        target_joint_id = -1
        target_dof_id = -1
        if transmission == "mjTRN_JOINT":
            target_joint_id = int(raw_model.actuator_trnid[actuator_id, 0])
            target_dof_id = int(raw_model.jnt_dofadr[target_joint_id])
        force_unit = dofs[target_dof_id].unit if target_dof_id >= 0 else "unknown"
        bias_type = _enum_name(mujoco.mjtBias, raw_model.actuator_biastype[actuator_id])
        if bias_type == "mjBIAS_AFFINE" and target_dof_id >= 0:
            ctrl_unit = "m" if dofs[target_dof_id].joint_type == "mjJNT_SLIDE" else "rad"
        else:
            ctrl_unit = force_unit
        lowered = name.lower()
        role = (
            "finger_position_servo" if "finger" in lowered else "arm_joint_torque" if "torq_j" in lowered else "other"
        )
        actuators.append(
            ActuatorLayout(
                index=actuator_id,
                name=name,
                target_joint_id=target_joint_id,
                target_dof_id=target_dof_id,
                transmission=transmission,
                role=role,
                ctrl_unit=ctrl_unit,
                force_unit=force_unit,
                gear=tuple(float(value) for value in raw_model.actuator_gear[actuator_id]),
                ctrl_range=tuple(float(value) for value in raw_model.actuator_ctrlrange[actuator_id]),
                force_range=tuple(float(value) for value in raw_model.actuator_forcerange[actuator_id]),
            )
        )

    sensors: list[SensorLayout] = []
    ft_site_id = -1
    ft_site_name = "unknown_ft_site"
    for sensor_id in range(model.nsensor):
        name = _name_or_fallback(model.sensor_id2name(sensor_id), "sensor", sensor_id)
        sensor_type = _enum_name(mujoco.mjtSensor, raw_model.sensor_type[sensor_id])
        object_type = _enum_name(mujoco.mjtObj, raw_model.sensor_objtype[sensor_id])
        object_id = int(raw_model.sensor_objid[sensor_id])
        object_name = mujoco.mj_id2name(raw_model, int(raw_model.sensor_objtype[sensor_id]), object_id)
        object_name = _name_or_fallback(object_name, object_type.lower(), object_id)
        dimension = int(raw_model.sensor_dim[sensor_id])
        if sensor_type == "mjSENS_FORCE":
            units = ("N",) * dimension
            role = "wrist_force"
            ft_site_id = object_id
            ft_site_name = object_name
        elif sensor_type == "mjSENS_TORQUE":
            units = ("N m",) * dimension
            role = "wrist_torque"
            if ft_site_id < 0:
                ft_site_id = object_id
                ft_site_name = object_name
        else:
            units = ("unknown",) * dimension
            role = "other"
        sensors.append(
            SensorLayout(
                index=sensor_id,
                name=name,
                sensor_type=sensor_type,
                address=int(raw_model.sensor_adr[sensor_id]),
                dimension=dimension,
                object_type=object_type,
                object_id=object_id,
                object_name=object_name,
                frame=f"site:{object_name}" if object_type == "mjOBJ_SITE" else object_name,
                units=units,
                role=role,
            )
        )
    if ft_site_id < 0:
        raise RuntimeError("connector model does not expose a MuJoCo wrist force/torque site sensor")

    bodies = tuple(
        NamedRole(
            index=body_id,
            name=_name_or_fallback(model.body_id2name(body_id), "body", body_id),
            role=_body_role(_name_or_fallback(model.body_id2name(body_id), "body", body_id)),
        )
        for body_id in range(model.nbody)
    )
    geoms_list: list[NamedRole] = []
    for geom_id in range(model.ngeom):
        name = _name_or_fallback(model.geom_id2name(geom_id), "geom", geom_id)
        body_id = int(raw_model.geom_bodyid[geom_id])
        geoms_list.append(NamedRole(geom_id, name, _geom_role(name, bodies[body_id].role)))
    geoms = tuple(geoms_list)
    tendons = tuple(
        NamedRole(
            index=tendon_id,
            name=_name_or_fallback(model.tendon_id2name(tendon_id), "tendon", tendon_id),
            role="tendon",
        )
        for tendon_id in range(model.ntendon)
    )
    flexes = tuple(
        NamedRole(
            index=flex_id,
            name=_name_or_fallback(
                mujoco.mj_id2name(raw_model, mujoco.mjtObj.mjOBJ_FLEX, flex_id),
                "flex",
                flex_id,
            ),
            role=(
                "soft_pad"
                if "soft_pad"
                in _name_or_fallback(
                    mujoco.mj_id2name(raw_model, mujoco.mjtObj.mjOBJ_FLEX, flex_id),
                    "flex",
                    flex_id,
                ).lower()
                else "other"
            ),
        )
        for flex_id in range(raw_model.nflex)
    )

    finger_joints = [
        joint_id
        for joint_id in range(model.njnt)
        if "finger_joint" in (_name_or_fallback(model.joint_id2name(joint_id), "joint", joint_id)).lower()
    ]
    finger_joints.sort(key=lambda joint_id: model.joint_id2name(joint_id) or "")
    finger_joints = [*finger_joints, -1, -1][:2]
    finger_dofs = [int(raw_model.jnt_dofadr[joint_id]) if joint_id >= 0 else -1 for joint_id in finger_joints]
    finger_actuators: list[int] = []
    for joint_id in finger_joints:
        match = next((item.index for item in actuators if item.target_joint_id == joint_id), -1)
        finger_actuators.append(match)
    qpos = np.asarray(data.qpos)
    closing_signs = [
        -float(np.sign(qpos[int(raw_model.jnt_qposadr[joint_id])]))
        if joint_id >= 0 and qpos[int(raw_model.jnt_qposadr[joint_id])] != 0
        else 0.0
        for joint_id in finger_joints
    ]
    finger_geom_ids = (
        tuple(item.index for item in geoms if item.role == "finger_left"),
        tuple(item.index for item in geoms if item.role == "finger_right"),
    )
    available_qfrc = tuple(name for name in QFRC_FIELDS if hasattr(data, name))
    missing_core_qfrc = tuple(name for name in CORE_QFRC_FIELDS if name not in available_qfrc)
    if missing_core_qfrc:
        raise RuntimeError(f"MuJoCo data is missing core generalized-force fields: {missing_core_qfrc}")
    return TelemetryLayout(
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        nsensordata=int(model.nsensordata),
        nbody=int(model.nbody),
        ntendon=int(model.ntendon),
        nflex=int(raw_model.nflex),
        timestep_s=float(raw_model.opt.timestep),
        qpos_coordinates=tuple(qpos_coordinates),
        dofs=tuple(dofs),
        actuators=tuple(actuators),
        sensors=tuple(sensors),
        bodies=bodies,
        geoms=geoms,
        tendons=tendons,
        flexes=flexes,
        ft_site_id=ft_site_id,
        ft_site_name=ft_site_name,
        finger_joint_ids=tuple(int(value) for value in finger_joints),
        finger_dof_ids=tuple(int(value) for value in finger_dofs),
        finger_actuator_ids=tuple(int(value) for value in finger_actuators),
        finger_closing_signs=tuple(closing_signs),
        finger_geom_ids=finger_geom_ids,
        available_qfrc_fields=available_qfrc,
        tendon_force_available=bool(model.ntendon and hasattr(data, "ten_force")),
    )


@dataclass(frozen=True)
class ContactEvent:
    time_s: float
    dt_s: float
    control_index: int
    physics_substep_index: int
    contact_index: int
    active: bool
    exclude: int
    efc_address: int
    condim: int
    geom1_id: int
    geom2_id: int
    flex1_id: int
    flex2_id: int
    element1_id: int
    element2_id: int
    vertex1_id: int
    vertex2_id: int
    geom1_name: str
    geom2_name: str
    flex1_name: str
    flex2_name: str
    body1_id: int
    body2_id: int
    body1_name: str
    body2_name: str
    geom1_role: str
    geom2_role: str
    body1_role: str
    body2_role: str
    category: str
    position_world: np.ndarray
    frame_world_rows: np.ndarray
    distance_m: float
    friction: np.ndarray
    wrench_on_geom2_contact: np.ndarray
    wrench_on_geom2_world: np.ndarray
    wrench_on_geom1_world: np.ndarray
    impulse_on_geom2_world: np.ndarray

    def copy(self) -> ContactEvent:
        return ContactEvent(
            **{
                **self.__dict__,
                "position_world": self.position_world.copy(),
                "frame_world_rows": self.frame_world_rows.copy(),
                "friction": self.friction.copy(),
                "wrench_on_geom2_contact": self.wrench_on_geom2_contact.copy(),
                "wrench_on_geom2_world": self.wrench_on_geom2_world.copy(),
                "wrench_on_geom1_world": self.wrench_on_geom1_world.copy(),
                "impulse_on_geom2_world": self.impulse_on_geom2_world.copy(),
            }
        )


@dataclass(frozen=True)
class PhysicsTelemetrySample:
    fields: Mapping[str, np.ndarray]
    contacts: tuple[ContactEvent, ...]


@dataclass(frozen=True)
class StepTelemetryBatch:
    """All independently-owned 500 Hz samples generated by one control action."""

    layout: TelemetryLayout
    control_index: int
    action: np.ndarray
    fields: Mapping[str, np.ndarray]
    contacts: tuple[ContactEvent, ...]

    @property
    def physics_substeps(self) -> int:
        return int(self.fields["time_s"].shape[0])

    @property
    def wrench_samples_world(self) -> np.ndarray:
        return np.asarray(self.fields["wrist_wrench_raw_world"], dtype=np.float64).copy()

    @property
    def wrench_samples_local(self) -> np.ndarray:
        return np.asarray(self.fields["wrist_wrench_raw_local"], dtype=np.float64).copy()

    def __getitem__(self, field: str) -> np.ndarray:
        return np.asarray(self.fields[field]).copy()

    def copy(self) -> StepTelemetryBatch:
        return StepTelemetryBatch(
            layout=self.layout,
            control_index=self.control_index,
            action=self.action.copy(),
            fields={name: np.asarray(values).copy() for name, values in self.fields.items()},
            contacts=tuple(event.copy() for event in self.contacts),
        )


def _copy_field(data: Any, name: str, shape: tuple[int, ...], *, required: bool = True) -> np.ndarray:
    if not hasattr(data, name):
        if required:
            raise RuntimeError(f"MuJoCo data does not expose required telemetry field {name!r}")
        return np.zeros(shape, dtype=np.float64)
    result = np.array(getattr(data, name), dtype=np.float64, copy=True)
    if result.shape != shape:
        raise RuntimeError(f"MuJoCo field {name!r} has shape {result.shape}, expected {shape}")
    return result


def contact_wrench_to_world(frame_world_rows: np.ndarray, wrench_contact: np.ndarray) -> np.ndarray:
    """Transform MuJoCo's contact-frame force:torque to world coordinates.

    ``mjContact.frame`` stores the contact axes as rows, unlike most MuJoCo
    rotation matrices. The torque remains about the contact point.
    """
    frame = np.asarray(frame_world_rows, dtype=np.float64).reshape(3, 3)
    wrench = np.asarray(wrench_contact, dtype=np.float64).reshape(6)
    result = np.concatenate((frame.T @ wrench[:3], frame.T @ wrench[3:]))
    if not np.isfinite(result).all():
        raise RuntimeError("non-finite contact wrench transformation")
    return result


def _dense_actuator_moment(data: Any, nu: int, nv: int) -> np.ndarray:
    """Expand MuJoCo's dense-or-sparse actuator moment storage."""
    values = np.array(data.actuator_moment, dtype=np.float64, copy=True)
    if values.shape == (nu, nv):
        return values
    dense = np.zeros((nu, nv), dtype=np.float64)
    row_counts = np.asarray(data.moment_rownnz, dtype=np.int64).reshape(nu)
    row_addresses = np.asarray(data.moment_rowadr, dtype=np.int64).reshape(nu)
    column_indices = np.asarray(data.moment_colind, dtype=np.int64)
    flat_values = values.reshape(-1)
    for row, (row_count, row_address) in enumerate(zip(row_counts, row_addresses, strict=True)):
        count = int(row_count)
        address = int(row_address)
        columns = column_indices[address : address + count]
        dense[row, columns] = flat_values[address : address + count]
    return dense


def _capture_contacts(
    env: Any,
    layout: TelemetryLayout,
    control_index: int,
    physics_substep_index: int,
) -> tuple[tuple[ContactEvent, ...], np.ndarray, np.ndarray, bool]:
    model = env.sim.model
    data = env.sim.data
    raw_model = getattr(model, "_model", model)
    raw_data = getattr(data, "_data", data)
    events: list[ContactEvent] = []
    finger_force_world = np.zeros((2, 3), dtype=np.float64)
    grip_candidate_bodies: list[set[int]] = [set(), set()]
    geom_to_side = {geom_id: side for side, geom_ids in enumerate(layout.finger_geom_ids) for geom_id in geom_ids}
    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        geom1_id, geom2_id = (int(value) for value in np.asarray(contact.geom, dtype=np.int32))
        flex1_id, flex2_id = (int(value) for value in np.asarray(contact.flex, dtype=np.int32))
        element1_id, element2_id = (int(value) for value in np.asarray(contact.elem, dtype=np.int32))
        vertex1_id, vertex2_id = (int(value) for value in np.asarray(contact.vert, dtype=np.int32))

        def endpoint(
            geom_id: int,
            flex_id: int,
        ) -> tuple[NamedRole, NamedRole, NamedRole]:
            if geom_id >= 0:
                geom = layout.geoms[geom_id]
                body_id = int(raw_model.geom_bodyid[geom_id])
                return geom, NamedRole(-1, "", "none"), layout.bodies[body_id]
            if flex_id >= 0:
                flex = layout.flexes[flex_id]
                return NamedRole(-1, "", flex.role), flex, NamedRole(-1, "", flex.role)
            unknown = NamedRole(-1, "", "other")
            return unknown, unknown, unknown

        geom1, flex1, body1 = endpoint(geom1_id, flex1_id)
        geom2, flex2, body2 = endpoint(geom2_id, flex2_id)
        frame = np.array(contact.frame, dtype=np.float64, copy=True).reshape(3, 3)
        contact_wrench = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(raw_model, raw_data, contact_index, contact_wrench)
        world_wrench = contact_wrench_to_world(frame, contact_wrench)
        impulse = world_wrench * layout.timestep_s
        exclude = int(getattr(contact, "exclude", 0))
        efc_address = int(contact.efc_address)
        event = ContactEvent(
            time_s=float(data.time),
            dt_s=layout.timestep_s,
            control_index=control_index,
            physics_substep_index=physics_substep_index,
            contact_index=contact_index,
            active=exclude == 0 and efc_address >= 0,
            exclude=exclude,
            efc_address=efc_address,
            condim=int(contact.dim),
            geom1_id=geom1_id,
            geom2_id=geom2_id,
            flex1_id=flex1_id,
            flex2_id=flex2_id,
            element1_id=element1_id,
            element2_id=element2_id,
            vertex1_id=vertex1_id,
            vertex2_id=vertex2_id,
            geom1_name=geom1.name,
            geom2_name=geom2.name,
            flex1_name=flex1.name,
            flex2_name=flex2.name,
            body1_id=body1.index,
            body2_id=body2.index,
            body1_name=body1.name,
            body2_name=body2.name,
            geom1_role=geom1.role,
            geom2_role=geom2.role,
            body1_role=body1.role,
            body2_role=body2.role,
            category=_contact_category(geom1.role, geom2.role),
            position_world=np.array(contact.pos, dtype=np.float64, copy=True),
            frame_world_rows=frame,
            distance_m=float(contact.dist),
            friction=np.array(contact.friction, dtype=np.float64, copy=True),
            wrench_on_geom2_contact=contact_wrench,
            wrench_on_geom2_world=world_wrench,
            wrench_on_geom1_world=-world_wrench,
            impulse_on_geom2_world=impulse,
        )
        events.append(event)
        if not event.active:
            continue
        if geom1_id in geom_to_side:
            side = geom_to_side[geom1_id]
            finger_force_world[side] += event.wrench_on_geom1_world[:3]
            if body2.role in {"object", "plug"}:
                grip_candidate_bodies[side].add(body2.index)
        if geom2_id in geom_to_side:
            side = geom_to_side[geom2_id]
            finger_force_world[side] += event.wrench_on_geom2_world[:3]
            if body1.role in {"object", "plug"}:
                grip_candidate_bodies[side].add(body1.index)

    inward = np.zeros(2, dtype=np.float64)
    if hasattr(raw_data, "xaxis"):
        for side, (joint_id, closing_sign) in enumerate(
            zip(layout.finger_joint_ids, layout.finger_closing_signs, strict=True)
        ):
            if joint_id < 0 or closing_sign == 0.0:
                continue
            inward_direction_world = closing_sign * np.asarray(raw_data.xaxis[joint_id], dtype=np.float64)
            # Contact force exerted by the finger on its counterpart is the
            # negative of the force that counterpart exerts on the finger.
            inward[side] = max(0.0, float(np.dot(-finger_force_world[side], inward_direction_world)))
    common_grasped_bodies = grip_candidate_bodies[0] & grip_candidate_bodies[1]
    bilateral_valid = bool(common_grasped_bodies and np.all(inward > 0.0))
    return tuple(events), finger_force_world, inward, bilateral_valid


def capture_physics_sample(
    env: Any,
    layout: TelemetryLayout,
    *,
    control_index: int,
    physics_substep_index: int,
) -> PhysicsTelemetrySample:
    """Copy every supported force-related field from the live ``MjData``."""
    data = env.sim.data
    raw_model = getattr(env.sim.model, "_model", env.sim.model)
    raw_data = getattr(data, "_data", data)
    # These arrays are optional pipeline products in MuJoCo. Compute them at
    # the exact post-step state instead of persisting stale or all-zero buffers.
    mujoco.mj_rnePostConstraint(raw_model, raw_data)
    local_wrench = np.asarray(env.wrench_sensor_local(), dtype=np.float64).reshape(6).copy()
    world_wrench = np.asarray(env.wrench_sensor_world(), dtype=np.float64).reshape(6).copy()
    contacts, finger_contact_force, finger_inward_force, bilateral_valid = _capture_contacts(
        env,
        layout,
        control_index,
        physics_substep_index,
    )
    soft_pad_contact_force_world = np.zeros(3, dtype=np.float64)
    for event in contacts:
        if not event.active:
            continue
        if event.geom1_role == "soft_pad":
            soft_pad_contact_force_world += event.wrench_on_geom1_world[:3]
        if event.geom2_role == "soft_pad":
            soft_pad_contact_force_world += event.wrench_on_geom2_world[:3]
    soft_pad = env.soft_pad_state()
    qfrc = {name: _copy_field(data, name, (layout.nv,)) for name in layout.available_qfrc_fields}
    finger_actuator_force = np.zeros(2, dtype=np.float64)
    finger_qfrc_actuator = np.zeros(2, dtype=np.float64)
    finger_qfrc_constraint = np.zeros(2, dtype=np.float64)
    actuator_force = _copy_field(data, "actuator_force", (layout.nu,))
    for side, (actuator_id, dof_id) in enumerate(zip(layout.finger_actuator_ids, layout.finger_dof_ids, strict=True)):
        if actuator_id >= 0:
            finger_actuator_force[side] = actuator_force[actuator_id]
        if dof_id >= 0:
            finger_qfrc_actuator[side] = qfrc["qfrc_actuator"][dof_id]
            finger_qfrc_constraint[side] = qfrc["qfrc_constraint"][dof_id]
    fields: dict[str, np.ndarray] = {
        "time_s": np.asarray(float(data.time), dtype=np.float64),
        "control_index": np.asarray(control_index, dtype=np.int64),
        "substep_index": np.asarray(physics_substep_index, dtype=np.int32),
        "sensordata": _copy_field(data, "sensordata", (layout.nsensordata,)),
        "wrist_wrench_raw_local": local_wrench,
        "wrist_wrench_raw_world": world_wrench,
        "ft_site_position_world": np.array(data.site_xpos[layout.ft_site_id], dtype=np.float64, copy=True),
        "ft_site_rotation_world": np.array(data.site_xmat[layout.ft_site_id], dtype=np.float64, copy=True).reshape(
            3, 3
        ),
        "qpos": _copy_field(data, "qpos", (layout.nq,)),
        "qvel": _copy_field(data, "qvel", (layout.nv,)),
        "qacc": _copy_field(data, "qacc", (layout.nv,)),
        "ctrl": _copy_field(data, "ctrl", (layout.nu,)),
        "actuator_force": actuator_force,
        "actuator_length": _copy_field(data, "actuator_length", (layout.nu,)),
        "actuator_velocity": _copy_field(data, "actuator_velocity", (layout.nu,)),
        "actuator_moment": _dense_actuator_moment(data, layout.nu, layout.nv),
        "xfrc_applied": _copy_field(data, "xfrc_applied", (layout.nbody, 6)),
        **qfrc,
        "cfrc_int": _copy_field(data, "cfrc_int", (layout.nbody, 6)),
        "cfrc_ext": _copy_field(data, "cfrc_ext", (layout.nbody, 6)),
        "ncon": np.asarray(int(data.ncon), dtype=np.int32),
        "finger_actuator_force": finger_actuator_force,
        "finger_qfrc_actuator": finger_qfrc_actuator,
        "finger_qfrc_constraint": finger_qfrc_constraint,
        "finger_contact_force_world": finger_contact_force,
        "finger_inward_contact_force": finger_inward_force,
        "bilateral_grip_force": np.asarray(
            float(np.min(finger_inward_force)) if bilateral_valid else 0.0,
            dtype=np.float64,
        ),
        "bilateral_grip_valid": np.asarray(bilateral_valid, dtype=np.bool_),
        "soft_pad_height": np.asarray(soft_pad.height, dtype=np.float64),
        "soft_pad_rest_surface_depth": np.asarray(soft_pad.rest_surface_depth, dtype=np.float64),
        "soft_pad_surface_depth": np.asarray(soft_pad.surface_depth, dtype=np.float64),
        "soft_pad_compression": np.asarray(soft_pad.compression, dtype=np.float64),
        "soft_pad_maximum_compression": np.asarray(soft_pad.maximum_compression, dtype=np.float64),
        "soft_pad_compression_fraction": np.asarray(soft_pad.compression_fraction, dtype=np.float64),
        "soft_pad_compression_rate": np.asarray(soft_pad.compression_rate, dtype=np.float64),
        "soft_pad_contact": np.asarray(soft_pad.contact, dtype=np.bool_),
        "soft_pad_contact_force_world": soft_pad_contact_force_world,
    }
    if layout.ntendon:
        fields["ten_length"] = _copy_field(data, "ten_length", (layout.ntendon,))
        fields["ten_velocity"] = _copy_field(data, "ten_velocity", (layout.ntendon,))
        if layout.tendon_force_available:
            fields["ten_force"] = _copy_field(data, "ten_force", (layout.ntendon,))
    for name, values in fields.items():
        array = np.asarray(values)
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise RuntimeError(f"non-finite MuJoCo telemetry field {name!r} at physics substep")
    return PhysicsTelemetrySample(fields=fields, contacts=contacts)


def stack_physics_samples(
    layout: TelemetryLayout,
    *,
    control_index: int,
    action: np.ndarray,
    samples: list[PhysicsTelemetrySample],
) -> StepTelemetryBatch:
    if not samples:
        raise ValueError("cannot stack an empty physics telemetry sample list")
    names = tuple(samples[0].fields)
    if any(tuple(sample.fields) != names for sample in samples[1:]):
        raise RuntimeError("physics telemetry fields changed within one control step")
    fields = {name: np.stack([np.asarray(sample.fields[name]) for sample in samples], axis=0) for name in names}
    contacts = tuple(event for sample in samples for event in sample.contacts)
    return StepTelemetryBatch(
        layout=layout,
        control_index=control_index,
        action=np.asarray(action, dtype=np.float64).copy(),
        fields=fields,
        contacts=contacts,
    )


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"cannot serialize {type(value).__name__} as telemetry metadata JSON")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, default=_json_default, sort_keys=True, separators=(",", ":"))


class Hdf5TelemetryWriter:
    """Append control, physics, and flat contact tables to a recoverable file."""

    def __init__(
        self,
        path: str | Path,
        layout: TelemetryLayout,
        *,
        metadata: Mapping[str, Any] | None = None,
        allocation_block_rows: int = 1,
    ) -> None:
        if h5py is None:
            raise RuntimeError(
                "HDF5 telemetry requires the optional dependency 'h5py'; "
                "install h5py in the MuJoCo environment or collect in memory only"
            )
        final_path = Path(path)
        if final_path.suffix.lower() not in {".h5", ".hdf5"}:
            final_path = final_path.with_suffix(".h5")
        self.final_path = final_path
        self.partial_path = final_path.with_name(f"{final_path.stem}.partial{final_path.suffix}")
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        for candidate in (self.final_path, self.partial_path):
            if candidate.exists():
                raise FileExistsError(f"refusing to overwrite telemetry file: {candidate}")
        self.layout = layout
        if allocation_block_rows <= 0:
            raise ValueError("allocation_block_rows must be positive")
        self._allocation_block_rows = int(allocation_block_rows)
        self._file = h5py.File(self.partial_path, "w")
        self._file.attrs["schema_id"] = TELEMETRY_SCHEMA_ID
        self._file.attrs["schema_version"] = TELEMETRY_SCHEMA_VERSION
        self._file.attrs["complete"] = False
        self._file.attrs["control_rows"] = 0
        self._file.attrs["physics_rows"] = 0
        self._file.attrs["contact_rows"] = 0
        self._control = self._file.create_group("control")
        self._physics = self._file.create_group("physics")
        self._contact = self._file.create_group("contact")
        self._control_datasets: dict[str, Any] = {}
        self._physics_datasets: dict[str, Any] = {}
        self._contact_datasets: dict[str, Any] = {}
        self._dataset_row_counts: dict[str, int] = {}
        meta = self._file.create_group("meta")
        string_dtype = h5py.string_dtype(encoding="utf-8")
        meta.create_dataset(
            "json",
            data=_json_dumps({"layout": layout.to_metadata(), "run": dict(metadata or {})}),
            dtype=string_dtype,
        )
        self._episode_json = meta.create_dataset(
            "episodes_json",
            shape=(0,),
            maxshape=(None,),
            chunks=(64,),
            dtype=string_dtype,
        )
        self._dataset_row_counts[self._episode_json.name] = 0
        self._episode_index = -1
        self._physics_fields: tuple[str, ...] | None = None
        self._control_rows = 0
        self._physics_rows = 0
        self._contact_rows = 0
        self._closed = False
        self._create_contact_datasets()

    @property
    def current_episode_index(self) -> int:
        return self._episode_index

    def begin_episode(self, metadata: Mapping[str, Any] | None = None) -> int:
        self._ensure_open()
        self._episode_index += 1
        self._append(self._episode_json, np.asarray([_json_dumps(dict(metadata or {}))], dtype=object))
        self._file.flush()
        return self._episode_index

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("telemetry writer is already closed")

    def _append(self, dataset: Any, values: np.ndarray) -> None:
        values = np.asarray(values)
        count = int(values.shape[0])
        if count == 0:
            return
        start = self._dataset_row_counts[dataset.name]
        required = start + count
        if required > int(dataset.shape[0]):
            block = self._allocation_block_rows
            capacity = ((required + block - 1) // block) * block
            dataset.resize(capacity, axis=0)
        dataset[start:required] = values
        self._dataset_row_counts[dataset.name] = required

    def _dataset(self, group: Any, name: str, trailing_shape: tuple[int, ...], dtype: Any) -> Any:
        chunks = (min(1024, max(1, 1024 // max(1, int(np.prod(trailing_shape))))), *trailing_shape)
        kwargs: dict[str, Any] = {
            "shape": (0, *trailing_shape),
            "maxshape": (None, *trailing_shape),
            "chunks": chunks,
            "dtype": dtype,
        }
        if np.issubdtype(np.dtype(dtype), np.number) and np.dtype(dtype).kind not in {"O", "U", "S"}:
            kwargs.update(compression="lzf", shuffle=True)
        dataset = group.create_dataset(name, **kwargs)
        self._dataset_row_counts[dataset.name] = 0
        return dataset

    def _ensure_physics_datasets(self, batch: StepTelemetryBatch) -> None:
        names = tuple(batch.fields)
        if self._physics_fields is not None:
            if names != self._physics_fields:
                raise ValueError("telemetry physics field layout changed between control steps")
            return
        self._physics_fields = names
        self._physics_datasets["episode_index"] = self._dataset(self._physics, "episode_index", (), np.int32)
        self._physics_datasets["control_row"] = self._dataset(self._physics, "control_row", (), np.int64)
        self._physics_datasets["contact_row_start"] = self._dataset(self._physics, "contact_row_start", (), np.int64)
        self._physics_datasets["contact_row_count"] = self._dataset(self._physics, "contact_row_count", (), np.int32)
        for name, values in batch.fields.items():
            array = np.asarray(values)
            self._physics_datasets[name] = self._dataset(self._physics, name, tuple(array.shape[1:]), array.dtype)

    def _ensure_control_datasets(self, action_shape: tuple[int, ...]) -> None:
        if "index" in self._control_datasets:
            if self._control_datasets["action"].shape[1:] != action_shape:
                raise ValueError("telemetry action shape changed between control steps")
            return
        string_dtype = h5py.string_dtype(encoding="utf-8")
        for name, dtype in (
            ("index", np.int64),
            ("environment_control_index", np.int64),
            ("episode_index", np.int32),
            ("time_start_s", np.float64),
            ("time_end_s", np.float64),
            ("physics_row_start", np.int64),
            ("physics_row_count", np.int32),
            ("contact_row_start", np.int64),
            ("contact_row_count", np.int32),
            ("reward", np.float64),
            ("done", np.bool_),
        ):
            self._control_datasets[name] = self._dataset(self._control, name, (), dtype)
        self._control_datasets["action"] = self._dataset(self._control, "action", action_shape, np.float64)
        for name in ("phase", "metadata_json"):
            dataset = self._control.create_dataset(
                name,
                shape=(0,),
                maxshape=(None,),
                chunks=(256,),
                dtype=string_dtype,
            )
            self._control_datasets[name] = dataset
            self._dataset_row_counts[dataset.name] = 0

    def _create_contact_datasets(self) -> None:
        string_dtype = h5py.string_dtype(encoding="utf-8")
        for name, dtype in (
            ("time_s", np.float64),
            ("dt_s", np.float64),
            ("environment_control_index", np.int64),
            ("episode_index", np.int32),
            ("control_row", np.int64),
            ("physics_row", np.int64),
            ("physics_substep_index", np.int32),
            ("contact_index", np.int32),
            ("active", np.bool_),
            ("exclude", np.int32),
            ("efc_address", np.int32),
            ("condim", np.int32),
            ("geom1_id", np.int32),
            ("geom2_id", np.int32),
            ("flex1_id", np.int32),
            ("flex2_id", np.int32),
            ("element1_id", np.int32),
            ("element2_id", np.int32),
            ("vertex1_id", np.int32),
            ("vertex2_id", np.int32),
            ("body1_id", np.int32),
            ("body2_id", np.int32),
            ("distance_m", np.float64),
        ):
            self._contact_datasets[name] = self._dataset(self._contact, name, (), dtype)
        for name, shape in (
            ("position_world", (3,)),
            ("frame_world_rows", (3, 3)),
            ("friction", (5,)),
            ("wrench_on_geom2_contact", (6,)),
            ("wrench_on_geom2_world", (6,)),
            ("wrench_on_geom1_world", (6,)),
            ("impulse_on_geom2_world", (6,)),
        ):
            self._contact_datasets[name] = self._dataset(self._contact, name, shape, np.float64)
        for name in (
            "geom1_name",
            "geom2_name",
            "flex1_name",
            "flex2_name",
            "body1_name",
            "body2_name",
            "geom1_role",
            "geom2_role",
            "body1_role",
            "body2_role",
            "category",
        ):
            dataset = self._contact.create_dataset(
                name,
                shape=(0,),
                maxshape=(None,),
                chunks=(256,),
                dtype=string_dtype,
            )
            self._contact_datasets[name] = dataset
            self._dataset_row_counts[dataset.name] = 0

    def append_control_step(
        self,
        batch: StepTelemetryBatch,
        *,
        action: np.ndarray | None = None,
        reward: float = np.nan,
        done: bool = False,
        phase: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._ensure_open()
        if self._episode_index < 0:
            self.begin_episode()
        if batch.layout.to_metadata() != self.layout.to_metadata():
            raise ValueError("telemetry batch layout does not match writer layout")
        action_array = np.asarray(batch.action if action is None else action, dtype=np.float64)
        self._ensure_control_datasets(tuple(action_array.shape))
        self._ensure_physics_datasets(batch)
        sample_count = batch.physics_substeps
        if sample_count <= 0:
            raise ValueError("cannot persist a control step without physics samples")
        physics_start = self._physics_rows
        contact_start = self._contact_rows

        events_by_substep: list[list[ContactEvent]] = [[] for _ in range(sample_count)]
        for event in batch.contacts:
            if not 0 <= event.physics_substep_index < sample_count:
                raise ValueError("contact event references a physics substep outside its control batch")
            events_by_substep[event.physics_substep_index].append(event)
        contact_counts = np.asarray([len(events) for events in events_by_substep], dtype=np.int32)
        contact_starts = contact_start + np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(contact_counts[:-1], dtype=np.int64))
        )
        common_physics = {
            "episode_index": np.full(sample_count, self._episode_index, dtype=np.int32),
            "control_row": np.full(sample_count, self._control_rows, dtype=np.int64),
            "contact_row_start": contact_starts,
            "contact_row_count": contact_counts,
        }
        for name, values in {**common_physics, **batch.fields}.items():
            self._append(self._physics_datasets[name], np.asarray(values))

        if batch.contacts:
            scalar_contact: dict[str, list[Any]] = {
                name: []
                for name in (
                    "time_s",
                    "dt_s",
                    "physics_substep_index",
                    "contact_index",
                    "active",
                    "exclude",
                    "efc_address",
                    "condim",
                    "geom1_id",
                    "geom2_id",
                    "flex1_id",
                    "flex2_id",
                    "element1_id",
                    "element2_id",
                    "vertex1_id",
                    "vertex2_id",
                    "body1_id",
                    "body2_id",
                    "distance_m",
                    "geom1_name",
                    "geom2_name",
                    "flex1_name",
                    "flex2_name",
                    "body1_name",
                    "body2_name",
                    "geom1_role",
                    "geom2_role",
                    "body1_role",
                    "body2_role",
                    "category",
                )
            }
            vector_contact: dict[str, list[np.ndarray]] = {
                name: []
                for name in (
                    "position_world",
                    "frame_world_rows",
                    "friction",
                    "wrench_on_geom2_contact",
                    "wrench_on_geom2_world",
                    "wrench_on_geom1_world",
                    "impulse_on_geom2_world",
                )
            }
            for event in batch.contacts:
                for name, values in scalar_contact.items():
                    values.append(getattr(event, name))
                for name, values in vector_contact.items():
                    values.append(np.asarray(getattr(event, name)))
            event_count = len(batch.contacts)
            common_contact = {
                "environment_control_index": np.full(event_count, batch.control_index, dtype=np.int64),
                "episode_index": np.full(event_count, self._episode_index, dtype=np.int32),
                "control_row": np.full(event_count, self._control_rows, dtype=np.int64),
                "physics_row": np.asarray(
                    [physics_start + event.physics_substep_index for event in batch.contacts],
                    dtype=np.int64,
                ),
            }
            for name, values in common_contact.items():
                self._append(self._contact_datasets[name], values)
            for name, values in scalar_contact.items():
                dataset = self._contact_datasets[name]
                dtype = object if dataset.dtype.kind == "O" else dataset.dtype
                self._append(dataset, np.asarray(values, dtype=dtype))
            for name, values in vector_contact.items():
                self._append(self._contact_datasets[name], np.stack(values))

        times = np.asarray(batch.fields["time_s"], dtype=np.float64)
        control_values: dict[str, np.ndarray] = {
            "index": np.asarray([self._control_rows], dtype=np.int64),
            "environment_control_index": np.asarray([batch.control_index], dtype=np.int64),
            "episode_index": np.asarray([self._episode_index], dtype=np.int32),
            "time_start_s": np.asarray([times[0] - self.layout.timestep_s], dtype=np.float64),
            "time_end_s": np.asarray([times[-1]], dtype=np.float64),
            "physics_row_start": np.asarray([physics_start], dtype=np.int64),
            "physics_row_count": np.asarray([sample_count], dtype=np.int32),
            "contact_row_start": np.asarray([contact_start], dtype=np.int64),
            "contact_row_count": np.asarray([len(batch.contacts)], dtype=np.int32),
            "reward": np.asarray([reward], dtype=np.float64),
            "done": np.asarray([done], dtype=np.bool_),
            "action": action_array.reshape((1, *action_array.shape)),
            "phase": np.asarray([str(phase)], dtype=object),
            "metadata_json": np.asarray([_json_dumps(dict(metadata or {}))], dtype=object),
        }
        for name, values in control_values.items():
            self._append(self._control_datasets[name], values)

        self._control_rows += 1
        self._physics_rows += sample_count
        self._contact_rows += len(batch.contacts)
        self._file.attrs["control_rows"] = self._control_rows
        self._file.attrs["physics_rows"] = self._physics_rows
        self._file.attrs["contact_rows"] = self._contact_rows
        self._file.flush()

    def close(self, *, complete: bool = True) -> Path:
        if self._closed:
            return self.final_path if complete and self.final_path.exists() else self.partial_path
        self._file.attrs["complete"] = bool(complete)
        for dataset_name, logical_rows in self._dataset_row_counts.items():
            dataset = self._file[dataset_name]
            if int(dataset.shape[0]) != logical_rows:
                dataset.resize(logical_rows, axis=0)
        self._file.flush()
        self._file.close()
        self._closed = True
        if complete:
            self.partial_path.replace(self.final_path)
            return self.final_path
        return self.partial_path

    def __enter__(self) -> Hdf5TelemetryWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc, traceback
        self.close(complete=exc_type is None)


__all__ = [
    "CORE_QFRC_FIELDS",
    "QFRC_FIELDS",
    "TELEMETRY_SCHEMA_ID",
    "TELEMETRY_SCHEMA_VERSION",
    "ActuatorLayout",
    "ContactEvent",
    "DofLayout",
    "Hdf5TelemetryWriter",
    "NamedRole",
    "PhysicsTelemetrySample",
    "QposLayout",
    "SensorLayout",
    "StepTelemetryBatch",
    "TelemetryLayout",
    "build_telemetry_layout",
    "capture_physics_sample",
    "contact_wrench_to_world",
    "stack_physics_samples",
]
