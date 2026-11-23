"""A reproducible, geometry-valid single-arm connector insertion scene.

The task uses a positive-clearance socket, separate visual and collision
representations, task cameras, explicit task-frame sites, and insertion
metrics that cannot be satisfied by merely touching the fixture.
"""

# MuJoCo GL must be configured before importing robosuite; ``T`` is the
# conventional upstream transform-utils alias.
# ruff: noqa: E402, N812

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from forcevla_connector.runtime import configure_mujoco_gl
from forcevla_connector.substep_trace import SubstepWrenchTraceMixin

configure_mujoco_gl()

from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils import transform_utils as T
from robosuite.utils.mjcf_utils import new_body
from robosuite.utils.mjcf_utils import new_element
from robosuite.utils.mjcf_utils import new_geom
from robosuite.utils.mjcf_utils import new_inertial
from robosuite.utils.mjcf_utils import new_joint
from robosuite.utils.mjcf_utils import new_site

from forcevla_connector.contact_stop import ContactStopProgress
from forcevla_connector.spec import DEFAULT_CONNECTOR_SPEC
from forcevla_connector.spec import DEFAULT_FIXTURE_POSE
from forcevla_connector.spec import ConnectorSpec
from forcevla_connector.spec import FixturePose
from forcevla_connector.spec import InsertionMetrics
from forcevla_connector.spec import compute_insertion_metrics
from forcevla_connector.spec import sample_soft_pad_height

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "connector_v1"
CONNECTOR_VISUAL_MESH = ASSET_DIR / "connector_nose.obj"
SOCKET_VISUAL_MESH = ASSET_DIR / "socket_housing.obj"
CONNECTOR_COLLISION_MESH = ASSET_DIR / "collision" / "connector_nose_collision.obj"
SOCKET_COLLISION_MESHES = tuple(
    ASSET_DIR / "collision" / name
    for name in (
        "socket_left_collision.obj",
        "socket_right_collision.obj",
        "socket_bottom_collision.obj",
        "socket_top_collision.obj",
        "socket_back_collision.obj",
        "socket_left_bevel_collision.obj",
        "socket_right_bevel_collision.obj",
        "socket_bottom_bevel_collision.obj",
        "socket_top_bevel_collision.obj",
    )
)

EEF_BODY_NAME = "gripper0_right_eef"
PLUG_BODY_NAME = "connector_v4"
PLUG_FREE_JOINT_NAME = "connector_v4_free_joint"
PLUG_TIP_SITE = "connector_v4_tip"
PLUG_COLLISION_PREFIX = "connector_v4_collision"
SOCKET_BODY_NAME = "socket_v3_fixture"
SOCKET_MOUTH_SITE = "socket_v3_mouth"
SOCKET_BOTTOM_SITE = "socket_v3_bottom"
SOCKET_COLLISION_PREFIX = "socket_v3_collision"
SOFT_PAD_BODY_PREFIX = "socket_soft_pad_cell"
SOFT_PAD_GEOM_PREFIX = "socket_soft_pad_surface"
SOFT_PAD_JOINT_PREFIX = "socket_soft_pad_compression"
FORCE_SENSOR_NAME = "gripper0_right_force_ee"
TORQUE_SENSOR_NAME = "gripper0_right_torque_ee"
OSC_TRANSLATION_OUTPUT_LIMIT = 0.025
OSC_ROTATION_OUTPUT_LIMIT = 0.35
# The connector housing is 36 mm wide along the finger closing axis. At
# +/-18 mm, the Panda pads begin each episode in light bilateral contact; the
# normal gripper controller supplies the holding force thereafter.
DEFAULT_GRASP_GRIPPER_QPOS = np.asarray([0.018, -0.018], dtype=np.float64)
OPEN_GRIPPER_QPOS = np.asarray([0.04, -0.04], dtype=np.float64)
# Upright, nose-down plug in a shallow physical cup, clear of the socket.
PICKUP_PLUG_POSITION = np.asarray([-0.04, -0.13, 0.920], dtype=np.float64)
PICKUP_PLUG_QUAT_WXYZ = np.asarray([0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0])
SOFT_PAD_CELL_COUNT = (4, 4)


@dataclass(frozen=True)
class SoftPadState:
    """Evaluator-only state for the hidden deformable pad."""

    height: float
    rest_surface_depth: float
    surface_depth: float
    compression: float
    maximum_compression: float
    compression_fraction: float
    compression_rate: float
    contact: bool

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def make_connector_controller_config(
    *,
    kp: tuple[float, ...] = (75.0, 75.0, 75.0, 100.0, 100.0, 100.0),
    damping_ratio: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    translation_output_limit: float = OSC_TRANSLATION_OUTPUT_LIMIT,
    rotation_output_limit: float = OSC_ROTATION_OUTPUT_LIMIT,
) -> dict[str, Any]:
    """Return a pinned Panda OSC config with unambiguous world-frame deltas."""
    if len(kp) != 6 or len(damping_ratio) != 6:
        raise ValueError("kp and damping_ratio must each contain six values")
    config = deepcopy(load_composite_controller_config(robot="Panda"))
    arm = config["body_parts"]["right"]
    arm.update(
        {
            "type": "OSC_POSE",
            "kp": list(kp),
            "damping_ratio": list(damping_ratio),
            "impedance_mode": "fixed",
            "input_type": "delta",
            "input_ref_frame": "world",
            "output_max": [translation_output_limit] * 3 + [rotation_output_limit] * 3,
            "output_min": [-translation_output_limit] * 3 + [-rotation_output_limit] * 3,
            "interpolation": None,
        }
    )
    return config


def set_connector_osc_gains(
    env: ConnectorInsertionEnv,
    kp: tuple[float, ...],
    damping_ratio: tuple[float, ...],
) -> None:
    """Switch fixed OSC gains between free-space and contact phases."""
    controller = env.robots[0].part_controllers["right"]
    kp_array = np.asarray(kp, dtype=np.float64)
    damping = np.asarray(damping_ratio, dtype=np.float64)
    if kp_array.shape != (6,) or damping.shape != (6,):
        raise ValueError("kp and damping_ratio must have shape (6,)")
    controller.kp = kp_array
    controller.kd = 2.0 * np.sqrt(kp_array) * damping


def _box_inertia(mass: float, full_size: tuple[float, float, float]) -> list[float]:
    x, y, z = full_size
    return [
        mass * (y * y + z * z) / 12.0,
        mass * (x * x + z * z) / 12.0,
        mass * (x * x + y * y) / 12.0,
    ]


def _append_material(asset: ET.Element, name: str, rgba: tuple[float, float, float, float], **kwargs: Any) -> None:
    asset.append(new_element("material", name, rgba=rgba, **kwargs))


def _append_mesh_asset(asset: ET.Element, name: str, path: Path) -> bool:
    if not path.is_file():
        return False
    asset.append(new_element("mesh", name, file=str(path)))
    return True


def _look_at_quat_wxyz(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo camera quaternion with local -Z looking at target and +Y up."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-8:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    camera_z = -forward
    camera_y = np.cross(camera_z, right)
    camera_y /= np.linalg.norm(camera_y)
    rotation = np.column_stack([right, camera_y, camera_z])
    quat_xyzw = T.mat2quat(rotation)
    return np.roll(quat_xyzw, 1)


def _add_task_cameras_and_lights(arena: TableArena, fixture_pose: FixturePose, *, pickup: bool = False) -> None:
    target = fixture_pose.position + np.array([0.0, 0.0, -0.018])
    camera_specs = {
        "insertion_front": np.array([0.48, -0.38, 1.08]),
        "insertion_side": np.array([0.48, 0.34, 1.00]),
    }
    for name, position in camera_specs.items():
        camera_target = target
        if pickup and name == "insertion_front":
            camera_target = (target + PICKUP_PLUG_POSITION) / 2.0
        arena.worldbody.append(
            new_element(
                "camera",
                name,
                mode="fixed",
                pos=position,
                quat=_look_at_quat_wxyz(position, camera_target),
                fovy=50 if pickup and name == "insertion_front" else 42,
            )
        )
    arena.worldbody.append(
        new_element(
            "light",
            "insertion_key",
            pos=[0.25, -0.35, 1.45],
            dir=[0.0, 0.25, -1.0],
            diffuse=[0.75, 0.75, 0.72],
            specular=[0.25, 0.25, 0.25],
            castshadow="true",
        )
    )
    arena.worldbody.append(
        new_element(
            "light",
            # A spotlight leaves the upper arm outside its cone, producing a
            # jagged black cutoff that looks like missing geometry.
            "insertion_fill",
            directional="true",
            pos=[-0.15, 0.35, 1.15],
            dir=[0.25, -0.15, -1.0],
            diffuse=[0.35, 0.38, 0.45],
            specular=[0.08, 0.08, 0.10],
            castshadow="false",
        )
    )


def _add_workcell_visuals(arena: TableArena) -> None:
    _append_material(
        arena.asset,
        "v3_antistatic_mat",
        (0.055, 0.065, 0.070, 1.0),
        specular=0.08,
        shininess=0.12,
    )
    _append_material(
        arena.asset,
        "v3_safety_stripe",
        (0.86, 0.64, 0.08, 1.0),
        specular=0.12,
        shininess=0.18,
    )
    mat = new_body("v3_workcell_mat", pos=[0.05, 0.0, 0.8035])
    mat.append(
        new_geom(
            "v3_workcell_mat_visual",
            "box",
            [0.34, 0.36, 0.003],
            group=1,
            material="v3_antistatic_mat",
            contype=0,
            conaffinity=0,
        )
    )
    for y in (-0.345, 0.345):
        mat.append(
            new_geom(
                f"v3_safety_stripe_{'neg' if y < 0 else 'pos'}",
                "box",
                [0.34, 0.008, 0.0032],
                pos=[0.0, y, 0.0003],
                group=1,
                material="v3_safety_stripe",
                contype=0,
                conaffinity=0,
            )
        )
    arena.worldbody.append(mat)


def _socket_bar(
    name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
) -> ET.Element:
    return new_geom(
        name,
        "box",
        size,
        pos=pos,
        group=0,
        rgba=[0.14, 0.17, 0.19, 0.02],
        friction=[0.65, 0.01, 0.0001],
        condim=4,
        solref=[0.012, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
    )


def _socket_collision_mesh_geom(name: str, mesh: str) -> ET.Element:
    return new_geom(
        name,
        "mesh",
        None,
        group=0,
        mesh=mesh,
        rgba=[0.14, 0.17, 0.19, 0.02],
        friction=[0.65, 0.01, 0.0001],
        condim=4,
        solref=[0.012, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
    )


def _add_socket_fixture(
    arena: TableArena,
    pose: FixturePose,
    spec: ConnectorSpec,
    soft_pad_height: float,
) -> None:
    _append_material(
        arena.asset,
        "v3_socket_metal",
        (0.32, 0.35, 0.38, 1.0),
        specular=0.72,
        shininess=0.58,
    )
    _append_material(
        arena.asset,
        "v3_socket_cavity",
        (0.018, 0.022, 0.024, 1.0),
        specular=0.04,
        shininess=0.05,
    )
    _append_material(
        arena.asset,
        "v3_soft_pad",
        (0.80, 0.88, 0.86, 1.0),
        specular=0.05,
        shininess=0.08,
    )
    has_visual_mesh = _append_mesh_asset(arena.asset, "v3_socket_housing_mesh", SOCKET_VISUAL_MESH)
    collision_asset_names: list[str] = []
    for path in SOCKET_COLLISION_MESHES:
        asset_name = f"v3_{path.stem}_mesh"
        if _append_mesh_asset(arena.asset, asset_name, path):
            collision_asset_names.append(asset_name)
    has_collision_meshes = len(collision_asset_names) == len(SOCKET_COLLISION_MESHES)

    quat = [math.cos(pose.yaw / 2.0), 0.0, 0.0, math.sin(pose.yaw / 2.0)]
    body = new_body(SOCKET_BODY_NAME, pos=pose.position, quat=quat)
    outer_x, outer_y = 0.035, 0.040
    inner_x, inner_y = spec.mouth_x / 2.0, spec.mouth_y / 2.0

    if has_collision_meshes:
        for asset_name in collision_asset_names:
            short_name = asset_name.removeprefix("v3_").removesuffix("_mesh")
            body.append(
                _socket_collision_mesh_geom(
                    f"{SOCKET_COLLISION_PREFIX}_{short_name}",
                    asset_name,
                )
            )
    else:
        # Conservative fallback: a straight positive-clearance channel without
        # a stepped lead-in.  This remains solvable even when OBJ assets are absent.
        half_z = spec.cavity_depth / 2.0
        z = -half_z
        x_bar = (outer_x - inner_x) / 2.0
        y_bar = (outer_y - inner_y) / 2.0
        for name, size, pos in (
            ("xneg", (x_bar, outer_y, half_z), (-(inner_x + x_bar), 0.0, z)),
            ("xpos", (x_bar, outer_y, half_z), (inner_x + x_bar, 0.0, z)),
            ("yneg", (inner_x, y_bar, half_z), (0.0, -(inner_y + y_bar), z)),
            ("ypos", (inner_x, y_bar, half_z), (0.0, inner_y + y_bar, z)),
            ("back", (inner_x, inner_y, 0.005), (0.0, 0.0, -spec.cavity_depth - 0.005)),
        ):
            body.append(_socket_bar(f"{SOCKET_COLLISION_PREFIX}_{name}", size, pos))
    if spec.mask_socket_interior:
        # Experimental RGB occlusion, not a physical lid: a fixed black render
        # surface below the lead-in hides both the pad and below-mouth probe.
        # Its geometry is independent of pad height, contact, and deformation.
        body.append(
            new_geom(
                "socket_interior_observation_mask",
                "box",
                [inner_x, inner_y, 0.0001],
                pos=[0, 0, -spec.guide_depth - 0.001],
                group=1,
                rgba=[0, 0, 0, 1],
                contype=0,
                conaffinity=0,
                mass=0,
            )
        )
    # Sixteen independently compliant cells approximate a deformable tissue pad
    # while remaining stable at the benchmark's 500 Hz physics rate.
    pad_span_x = spec.mouth_x - 0.003
    pad_span_y = spec.mouth_y - 0.003
    cell_pitch_x = pad_span_x / SOFT_PAD_CELL_COUNT[0]
    cell_pitch_y = pad_span_y / SOFT_PAD_CELL_COUNT[1]
    cell_half_size = (0.46 * cell_pitch_x, 0.46 * cell_pitch_y, 0.5 * soft_pad_height)
    pad_center_z = -spec.cavity_depth + 0.5 * soft_pad_height
    for row in range(SOFT_PAD_CELL_COUNT[0]):
        x = (row - 0.5 * (SOFT_PAD_CELL_COUNT[0] - 1)) * cell_pitch_x
        for column in range(SOFT_PAD_CELL_COUNT[1]):
            y = (column - 0.5 * (SOFT_PAD_CELL_COUNT[1] - 1)) * cell_pitch_y
            suffix = f"{row}_{column}"
            cell = new_body(
                f"{SOFT_PAD_BODY_PREFIX}_{suffix}",
                pos=[x, y, pad_center_z],
                gravcomp=1.0,
            )
            cell.append(
                new_joint(
                    f"{SOFT_PAD_JOINT_PREFIX}_{suffix}",
                    type="slide",
                    axis=[0, 0, 1],
                    limited=True,
                    range=[-spec.soft_pad_max_compression, 0.0002],
                    stiffness=95.0,
                    damping=1.25,
                    springref=0.0,
                    armature=0.002,
                )
            )
            cell.append(
                new_geom(
                    f"{SOFT_PAD_GEOM_PREFIX}_{suffix}",
                    "box",
                    cell_half_size,
                    mass=0.004,
                    group=0,
                    material="v3_soft_pad",
                    contype=2,
                    conaffinity=0,
                    friction=[0.9, 0.01, 0.0001],
                    condim=3,
                    solref=[0.012, 1.0],
                    solimp=[0.9, 0.97, 0.001, 0.5, 2.0],
                )
            )
            body.append(cell)
    if has_visual_mesh:
        body.append(
            new_geom(
                "socket_v3_housing_visual",
                "mesh",
                None,
                group=1,
                mesh="v3_socket_housing_mesh",
                material="v3_socket_metal",
                contype=0,
                conaffinity=0,
            )
        )
    else:
        # Functional fallback keeps a clean visual if assets have not yet been generated.
        for axis, sign, size, pos in (
            (
                "x",
                -1,
                ((outer_x - inner_x) / 2, outer_y, spec.cavity_depth / 2),
                (-(outer_x + inner_x) / 2, 0, -spec.cavity_depth / 2),
            ),
            (
                "x",
                1,
                ((outer_x - inner_x) / 2, outer_y, spec.cavity_depth / 2),
                ((outer_x + inner_x) / 2, 0, -spec.cavity_depth / 2),
            ),
            (
                "y",
                -1,
                (inner_x, (outer_y - inner_y) / 2, spec.cavity_depth / 2),
                (0, -(outer_y + inner_y) / 2, -spec.cavity_depth / 2),
            ),
            (
                "y",
                1,
                (inner_x, (outer_y - inner_y) / 2, spec.cavity_depth / 2),
                (0, (outer_y + inner_y) / 2, -spec.cavity_depth / 2),
            ),
        ):
            body.append(
                new_geom(
                    f"socket_v3_fallback_{axis}_{sign}",
                    "box",
                    size,
                    pos=pos,
                    group=1,
                    material="v3_socket_metal",
                    contype=0,
                    conaffinity=0,
                )
            )
    for index, (x, y) in enumerate(((-0.027, -0.032), (-0.027, 0.032), (0.027, -0.032), (0.027, 0.032))):
        body.append(
            new_geom(
                f"socket_v3_screw_{index}",
                "cylinder",
                [0.0024, 0.0012],
                pos=[x, y, 0.0012],
                group=1,
                rgba=[0.12, 0.13, 0.14, 1.0],
                contype=0,
                conaffinity=0,
            )
        )
    body.append(new_site(SOCKET_MOUTH_SITE, rgba=[0, 0, 0, 0], pos=[0, 0, 0], size=[0.001]))
    body.append(
        new_site(
            SOCKET_BOTTOM_SITE,
            rgba=[0, 0, 0, 0],
            pos=[0, 0, -spec.cavity_depth],
            size=[0.001],
        )
    )
    arena.worldbody.append(body)


def _add_graspable_connector(arena: TableArena, spec: ConnectorSpec) -> None:
    _append_material(
        arena.asset,
        "v3_connector_metal",
        (0.68, 0.70, 0.72, 1.0),
        specular=0.82,
        shininess=0.72,
    )
    _append_material(
        arena.asset,
        "v3_connector_housing",
        (0.025, 0.030, 0.034, 1.0),
        specular=0.16,
        shininess=0.18,
    )
    has_visual_mesh = _append_mesh_asset(arena.asset, "connector_v4_nose_mesh", CONNECTOR_VISUAL_MESH)
    has_collision_mesh = _append_mesh_asset(
        arena.asset,
        "connector_v4_nose_collision_mesh",
        CONNECTOR_COLLISION_MESH,
    )

    mass = 0.12
    plug = new_body(PLUG_BODY_NAME, pos=[0.0, 0.0, 1.0])
    plug.append(new_joint(PLUG_FREE_JOINT_NAME, type="free", damping=0.001))
    plug.append(
        new_inertial(
            pos=[0.0, 0.0, 0.040],
            mass=mass,
            diaginertia=_box_inertia(mass, (0.036, 0.028, 0.098)),
        )
    )
    # Mesh coordinates are socket-aligned (16 x 24 mm, insertion tip at -Z).
    # This proper rotation swaps X/Y into the Panda tool frame and maps -Z to
    # the tool's outward +Z insertion axis.
    mesh_quat = [0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0]
    mesh_pos = [0.0, 0.0, spec.tip_from_eef - spec.plug_length / 2.0]
    if has_collision_mesh:
        plug.append(
            new_geom(
                f"{PLUG_COLLISION_PREFIX}_nose",
                "mesh",
                None,
                pos=mesh_pos,
                quat=mesh_quat,
                group=0,
                mesh="connector_v4_nose_collision_mesh",
                rgba=[0.65, 0.67, 0.69, 0.02],
                contype=3,
                conaffinity=3,
                friction=[0.55, 0.008, 0.0001],
                condim=4,
                solref=[0.012, 1.0],
                solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
            )
        )
    else:
        plug.append(
            new_geom(
                f"{PLUG_COLLISION_PREFIX}_shaft",
                "box",
                [spec.plug_y / 2.0, spec.plug_x / 2.0, spec.plug_length / 2.0],
                pos=mesh_pos,
                group=0,
                rgba=[0.65, 0.67, 0.69, 0.02],
                contype=3,
                conaffinity=3,
                friction=[0.55, 0.008, 0.0001],
                condim=4,
                solref=[0.012, 1.0],
                solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
            )
        )
    if has_visual_mesh:
        plug.append(
            new_geom(
                "connector_v4_nose_visual",
                "mesh",
                None,
                pos=mesh_pos,
                quat=mesh_quat,
                group=1,
                mesh="connector_v4_nose_mesh",
                material="v3_connector_metal",
                contype=0,
                conaffinity=0,
            )
        )
    else:
        plug.append(
            new_geom(
                "connector_v4_nose_visual",
                "box",
                [spec.plug_y / 2.0, spec.plug_x / 2.0, spec.plug_length / 2.0],
                pos=[0.0, 0.0, spec.tip_from_eef - spec.plug_length / 2.0],
                group=1,
                material="v3_connector_metal",
                contype=0,
                conaffinity=0,
            )
        )
    plug.append(
        new_geom(
            "connector_v4_housing_collision",
            "box",
            [0.018, 0.014, 0.024],
            pos=[0.0, 0.0, 0.016],
            group=0,
            rgba=[0.025, 0.030, 0.034, 0.02],
            friction=[2.0, 0.05, 0.0001],
            condim=4,
            solref=[0.01, 0.7],
            solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
        )
    )
    plug.append(
        new_geom(
            "connector_v4_housing_visual",
            "box",
            [0.018, 0.014, 0.024],
            pos=[0.0, 0.0, 0.016],
            group=1,
            material="v3_connector_housing",
            contype=0,
            conaffinity=0,
        )
    )
    plug.append(
        new_site(
            PLUG_TIP_SITE,
            rgba=[1.0, 0.3, 0.1, 0.0],
            pos=[0.0, 0.0, spec.tip_from_eef],
            size=[0.001],
        )
    )
    arena.worldbody.append(plug)


def _add_pickup_stand(arena: TableArena, spec: ConnectorSpec) -> None:
    """Support the free plug by contact; leave its housing accessible to fingers."""
    x, y, z = PICKUP_PLUG_POSITION
    floor_z = z - spec.tip_from_eef
    stand = new_body("connector_pickup_stand", pos=[x, y, floor_z])
    # The nose's world cross-section is 16 x 24 mm after the tool rotation.
    parts = [
        ("base", [0.035, 0.035, 0.010], [0, 0, -0.010]),
        ("left", [0.004, 0.021, 0.010], [-0.015, 0, 0.010]),
        ("right", [0.004, 0.021, 0.010], [0.015, 0, 0.010]),
        ("front", [0.011, 0.004, 0.010], [0, -0.019, 0.010]),
        ("back", [0.011, 0.004, 0.010], [0, 0.019, 0.010]),
    ]
    for name, size, pos in parts:
        stand.append(
            new_geom(
                f"pickup_stand_{name}",
                "box",
                size,
                pos=pos,
                group=0,
                rgba=[0.16, 0.40, 0.49, 1.0],
                friction=[0.8, 0.01, 0.0001],
                solref=[0.01, 1.0],
            )
        )
    arena.worldbody.append(stand)


class ConnectorInsertionEnv(SubstepWrenchTraceMixin, Lift):
    """Panda physically grasping an independent connector + fixed socket."""

    def __init__(
        self,
        *args: Any,
        connector_spec: ConnectorSpec = DEFAULT_CONNECTOR_SPEC,
        fixture_pose: FixturePose = DEFAULT_FIXTURE_POSE,
        soft_pad_height: float | None = None,
        initial_arm_qpos: np.ndarray | None = None,
        initial_gripper_qpos: np.ndarray | None = None,
        start_mode: str = "held",
        **kwargs: Any,
    ) -> None:
        connector_spec.validate()
        self.connector_spec = connector_spec
        self.fixture_pose = fixture_pose
        if start_mode not in ("held", "pickup"):
            raise ValueError("start_mode must be held or pickup")
        self.start_mode = start_mode
        self.pickup_completed = False
        self.contact_stop = ContactStopProgress()
        self._contact_stop_time = None
        self._contact_stop_tip = None
        if soft_pad_height is None:
            soft_pad_height = 0.5 * (connector_spec.soft_pad_height_min + connector_spec.soft_pad_height_max)
        self.soft_pad_height = float(soft_pad_height)
        if not connector_spec.soft_pad_height_min <= self.soft_pad_height <= connector_spec.soft_pad_height_max:
            raise ValueError(
                "soft_pad_height must be within "
                f"[{connector_spec.soft_pad_height_min}, {connector_spec.soft_pad_height_max}]"
            )
        self._initial_arm_qpos = self._validated_initial_qpos(
            initial_arm_qpos,
            size=7,
            name="initial_arm_qpos",
        )
        self._initial_gripper_qpos = self._validated_initial_qpos(
            (OPEN_GRIPPER_QPOS if start_mode == "pickup" else DEFAULT_GRASP_GRIPPER_QPOS)
            if initial_gripper_qpos is None
            else initial_gripper_qpos,
            size=2,
            name="initial_gripper_qpos",
        )
        super().__init__(*args, **kwargs)

    @staticmethod
    def _validated_initial_qpos(
        value: np.ndarray | None,
        *,
        size: int,
        name: str,
    ) -> np.ndarray | None:
        if value is None:
            return None
        result = np.asarray(value, dtype=np.float64)
        if result.shape != (size,) or not np.isfinite(result).all():
            raise ValueError(f"{name} must contain {size} finite values")
        return result.copy()

    def _load_model(self) -> None:
        super(Lift, self)._load_model()
        robot = self.robots[0]
        if self._initial_arm_qpos is not None:
            robot.init_qpos = self._initial_arm_qpos.copy()
        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)
        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        arena.set_origin([0, 0, 0])
        _add_workcell_visuals(arena)
        _add_socket_fixture(arena, self.fixture_pose, self.connector_spec, self.soft_pad_height)
        _add_graspable_connector(arena, self.connector_spec)
        if self.start_mode == "pickup":
            _add_pickup_stand(arena, self.connector_spec)
        _add_task_cameras_and_lights(arena, self.fixture_pose, pickup=self.start_mode == "pickup")

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[],
        )
        option = self.model.root.find("option")
        if option is None:
            option = ET.SubElement(self.model.root, "option")
        option.set("integrator", "implicitfast")

    def _setup_references(self) -> None:
        super(Lift, self)._setup_references()
        self.plug_body_id = self.sim.model.body_name2id(PLUG_BODY_NAME)
        self.plug_joint_id = self.sim.model.joint_name2id(PLUG_FREE_JOINT_NAME)
        self.plug_tip_site_id = self.sim.model.site_name2id(PLUG_TIP_SITE)
        self.eef_body_id = self.sim.model.body_name2id(EEF_BODY_NAME)
        self.socket_body_id = self.sim.model.body_name2id(SOCKET_BODY_NAME)
        self.socket_mouth_site_id = self.sim.model.site_name2id(SOCKET_MOUTH_SITE)
        self.soft_pad_joint_ids = np.asarray(
            [
                joint_id
                for joint_id in range(self.sim.model.njnt)
                if (self.sim.model.joint_id2name(joint_id) or "").startswith(SOFT_PAD_JOINT_PREFIX)
            ],
            dtype=np.int32,
        )
        self.soft_pad_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in range(self.sim.model.ngeom)
                if (self.sim.model.geom_id2name(geom_id) or "").startswith(SOFT_PAD_GEOM_PREFIX)
            ],
            dtype=np.int32,
        )
        expected_cells = SOFT_PAD_CELL_COUNT[0] * SOFT_PAD_CELL_COUNT[1]
        if self.soft_pad_joint_ids.size != expected_cells or self.soft_pad_geom_ids.size != expected_cells:
            raise RuntimeError("compiled connector model does not contain every deformable soft-pad cell")
        raw_model = getattr(self.sim.model, "_model", self.sim.model)
        self.soft_pad_qpos_ids = np.asarray(raw_model.jnt_qposadr[self.soft_pad_joint_ids], dtype=np.int32)
        self.soft_pad_dof_ids = np.asarray(raw_model.jnt_dofadr[self.soft_pad_joint_ids], dtype=np.int32)

    def _setup_observables(self):
        return super(Lift, self)._setup_observables()

    def _reset_internal(self) -> None:
        self.contact_stop = ContactStopProgress()
        self._contact_stop_time = None
        self._contact_stop_tip = None
        super(Lift, self)._reset_internal()
        if self._initial_gripper_qpos is not None:
            self.robots[0].set_gripper_joint_positions(
                self._initial_gripper_qpos,
                gripper_arm="right",
            )
        self.sim.forward()
        eef_position = np.asarray(self.sim.data.body_xpos[self.eef_body_id], dtype=np.float64)
        eef_quat_wxyz = np.asarray(self.sim.data.body_xquat[self.eef_body_id], dtype=np.float64)
        self.pickup_completed = self.start_mode == "held"
        if self.start_mode == "pickup":
            eef_position = PICKUP_PLUG_POSITION
            eef_quat_wxyz = PICKUP_PLUG_QUAT_WXYZ
        self.sim.data.set_joint_qpos(
            PLUG_FREE_JOINT_NAME,
            np.concatenate((eef_position, eef_quat_wxyz)),
        )
        self.sim.data.set_joint_qvel(PLUG_FREE_JOINT_NAME, np.zeros(6, dtype=np.float64))
        self.sim.forward()

    def step(self, action: np.ndarray) -> Any:
        result = super().step(action)
        # Require the tip to clear the 20 mm cup, with a bilateral physical grip.
        if self.start_mode == "pickup" and not self.pickup_completed:
            lifted = self.sim.data.body_xpos[self.plug_body_id, 2] > PICKUP_PLUG_POSITION[2] + 0.03
            if lifted and self.connector_is_grasped():
                self.pickup_completed = True
        return result

    def _update_observables(self, force: bool = False) -> Any:  # noqa: FBT001, FBT002
        result = super()._update_observables(force=force)
        if not getattr(self, "_capture_substep_telemetry", False):
            return result
        now = float(self.sim.data.time)
        tip = self.plug_pose()[0]
        if self._contact_stop_time is not None and now > self._contact_stop_time:
            dt = now - self._contact_stop_time
            speed = float(np.linalg.norm(tip - self._contact_stop_tip) / dt)
            pad = self.soft_pad_state()
            self.contact_stop.update(
                spec=self.connector_spec,
                dt=dt,
                picked_up=self.pickup_completed,
                grasped=self.connector_is_grasped(),
                contact=pad.contact,
                geometry_ok=self.insertion_metrics().geometry_success,
                peak_compression=pad.maximum_compression,
                speed_m_s=speed,
                wall_force_n=self.socket_wall_force(),
            )
        self._contact_stop_time = now
        self._contact_stop_tip = tip.copy()
        return result

    def socket_wall_force(self) -> float:
        """Sum magnitudes of plug/housing contact loads, excluding the soft pad."""
        model = getattr(self.sim.model, "_model", self.sim.model)
        data = getattr(self.sim.data, "_data", self.sim.data)
        total = 0.0
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            a, b = map(int, contact.geom)
            if min(a, b) < 0 or contact.efc_address < 0 or int(getattr(contact, "exclude", 0)):
                continue
            if {int(model.geom_bodyid[a]), int(model.geom_bodyid[b])} != {self.plug_body_id, self.socket_body_id}:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, wrench)
            total += float(np.linalg.norm(wrench[:3]))
        return total

    def contact_stop_diagnostics(self) -> dict[str, float | bool | str]:
        return {
            "contact_stop_hold_seconds": self.contact_stop.hold_seconds,
            "contact_stop_required_seconds": self.connector_spec.contact_stop_hold_seconds,
            "contact_stop_completed": self.contact_stop.completed,
            "contact_stop_overpressed": self.contact_stop.overpressed,
            "contact_stop_speed_mm_s": self.contact_stop.speed_m_s * 1000,
            "contact_stop_phase": self.contact_stop.reason,
            "socket_wall_force_N": self.socket_wall_force(),
            "compression_metric": "maximum_cell",
            "success_lateral_tolerance_mm": self.connector_spec.success_lateral_tolerance * 1000,
            "success_angle_deg": self.connector_spec.success_angle_deg,
        }

    def _soft_pad_contact(self) -> bool:
        raw_model = getattr(self.sim.model, "_model", self.sim.model)
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            if int(getattr(contact, "exclude", 0)) != 0 or int(contact.efc_address) < 0:
                continue
            geom_ids = np.asarray(contact.geom, dtype=np.int32)
            for side, geom_id in enumerate(geom_ids):
                if geom_id not in self.soft_pad_geom_ids:
                    continue
                other_id = int(geom_ids[1 - side])
                if other_id >= 0 and int(raw_model.geom_bodyid[other_id]) == self.plug_body_id:
                    return True
        return False

    def soft_pad_state(self) -> SoftPadState:
        displacement = np.asarray(self.sim.data.qpos[self.soft_pad_qpos_ids], dtype=np.float64)
        velocity = np.asarray(self.sim.data.qvel[self.soft_pad_dof_ids], dtype=np.float64)
        compression_by_cell = np.maximum(0.0, -displacement)
        compression = float(np.mean(compression_by_cell))
        rest_surface_depth = self.connector_spec.cavity_depth - self.soft_pad_height
        return SoftPadState(
            height=self.soft_pad_height,
            rest_surface_depth=rest_surface_depth,
            surface_depth=rest_surface_depth + compression,
            compression=compression,
            maximum_compression=float(np.max(compression_by_cell)),
            compression_fraction=compression / self.soft_pad_height,
            compression_rate=float(np.mean(-velocity)),
            contact=self._soft_pad_contact(),
        )

    def plug_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tip = np.array(self.sim.data.site_xpos[self.plug_tip_site_id], dtype=np.float64)
        pos = np.array(self.sim.data.body_xpos[self.plug_body_id], dtype=np.float64)
        rotation = np.array(self.sim.data.body_xmat[self.plug_body_id], dtype=np.float64).reshape(3, 3)
        return tip, pos, rotation

    def socket_pose(self) -> tuple[np.ndarray, np.ndarray]:
        mouth = np.array(self.sim.data.site_xpos[self.socket_mouth_site_id], dtype=np.float64)
        rotation = np.array(self.sim.data.body_xmat[self.socket_body_id], dtype=np.float64).reshape(3, 3)
        return mouth, rotation

    def insertion_metrics(self) -> InsertionMetrics:
        tip, _pos, plug_rotation = self.plug_pose()
        mouth, socket_rotation = self.socket_pose()
        pad = self.soft_pad_state()
        return compute_insertion_metrics(
            plug_tip_world=tip,
            plug_rotation_world=plug_rotation,
            socket_mouth_world=mouth,
            socket_rotation_world=socket_rotation,
            soft_pad_rest_surface_depth=pad.rest_surface_depth,
            soft_pad_surface_depth=pad.surface_depth,
            soft_pad_contact=pad.contact,
            soft_pad_maximum_compression=pad.maximum_compression,
            spec=self.connector_spec,
        )

    def task_success(self) -> bool:
        """A completed held stop remains successful after a gentle release."""
        metrics = self.insertion_metrics()
        return bool(
            self.contact_stop.completed
            and not self.contact_stop.overpressed
            and metrics.geometry_success
            and metrics.soft_pad_contact
        )

    def _check_success(self) -> bool:
        return self.task_success()

    def reward(self, action=None) -> float:
        metrics = self.insertion_metrics()
        if self.task_success():
            return 1.0
        depth_progress = np.clip(metrics.depth / metrics.soft_pad_rest_surface_depth, 0.0, 1.0)
        lateral_scale = max(self.connector_spec.success_lateral_tolerance, 1e-6)
        alignment = math.exp(-((metrics.lateral_norm / lateral_scale) ** 2))
        compression_error = abs(
            self.soft_pad_state().maximum_compression - self.connector_spec.soft_pad_target_compression
        )
        compression_score = math.exp(-((compression_error / self.connector_spec.soft_pad_compression_tolerance) ** 2))
        return float(0.35 * depth_progress + 0.1 * alignment + 0.45 * compression_score * metrics.soft_pad_contact)

    def wrench_sensor_local(self) -> np.ndarray:
        values = []
        for name in (FORCE_SENSOR_NAME, TORQUE_SENSOR_NAME):
            sensor_id = self.sim.model.sensor_name2id(name)
            address = self.sim.model.sensor_adr[sensor_id]
            dimension = self.sim.model.sensor_dim[sensor_id]
            values.append(np.array(self.sim.data.sensordata[address : address + dimension], dtype=np.float64))
        return np.concatenate(values)

    def wrench_sensor_world(self, local_bias: np.ndarray | None = None) -> np.ndarray:
        local = self.wrench_sensor_local()
        if local_bias is not None:
            local = local - np.asarray(local_bias, dtype=np.float64).reshape(6)
        force_sensor_id = self.sim.model.sensor_name2id(FORCE_SENSOR_NAME)
        site_id = int(self.sim.model.sensor_objid[force_sensor_id])
        rotation = np.array(self.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
        return np.concatenate([rotation @ local[:3], rotation @ local[3:]])

    def relevant_contacts(self) -> list[tuple[str, str, float]]:
        records: list[tuple[str, str, float]] = []
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            geom_ids = np.asarray(contact.geom, dtype=np.int32)
            first = (
                self.sim.model.geom_id2name(int(geom_ids[0])) or str(geom_ids[0])
                if geom_ids[0] >= 0
                else str(geom_ids[0])
            )
            second = (
                self.sim.model.geom_id2name(int(geom_ids[1])) or str(geom_ids[1])
                if geom_ids[1] >= 0
                else str(geom_ids[1])
            )
            pair = f"{first} {second}".lower()
            if PLUG_COLLISION_PREFIX in pair or SOCKET_COLLISION_PREFIX in pair or SOFT_PAD_GEOM_PREFIX in pair:
                records.append((first, second, float(contact.dist)))
        return records

    def connector_is_grasped(self) -> bool:
        """Return whether both finger pads physically contact the free connector."""

        contacting_sides: set[str] = set()
        raw_model = getattr(self.sim.model, "_model", self.sim.model)
        for index in range(self.sim.data.ncon):
            contact = self.sim.data.contact[index]
            if int(getattr(contact, "exclude", 0)) != 0 or int(contact.efc_address) < 0:
                continue
            geom1_id = int(contact.geom1)
            geom2_id = int(contact.geom2)
            if geom1_id < 0 or geom2_id < 0:
                continue
            body1_id = int(raw_model.geom_bodyid[geom1_id])
            body2_id = int(raw_model.geom_bodyid[geom2_id])
            if self.plug_body_id not in {body1_id, body2_id}:
                continue
            other_geom_id = geom2_id if body1_id == self.plug_body_id else geom1_id
            other_name = (self.sim.model.geom_id2name(other_geom_id) or "").lower()
            if "finger1" in other_name or "finger_joint1" in other_name:
                contacting_sides.add("left")
            elif "finger2" in other_name or "finger_joint2" in other_name:
                contacting_sides.add("right")
        return contacting_sides == {"left", "right"}

    def has_forbidden_contact(self) -> bool:
        for first, second, _distance in self.relevant_contacts():
            pair = f"{first} {second}".lower()
            plug_hit = PLUG_COLLISION_PREFIX in pair
            fixture_hit = SOCKET_COLLISION_PREFIX in pair
            soft_pad_hit = SOFT_PAD_GEOM_PREFIX in pair
            if plug_hit and fixture_hit:
                continue
            if plug_hit and soft_pad_hit:
                continue
            if plug_hit and "table" in pair:
                return True
            if fixture_hit and any(token in pair for token in ("gripper", "finger", "hand")):
                return True
        return False


def make_connector_env(
    *,
    fixture_pose: FixturePose = DEFAULT_FIXTURE_POSE,
    connector_spec: ConnectorSpec = DEFAULT_CONNECTOR_SPEC,
    soft_pad_height: float | None = None,
    seed: int | None = None,
    has_renderer: bool = False,
    has_offscreen_renderer: bool = False,
    use_camera_obs: bool = False,
    camera_names: list[str] | None = None,
    camera_height: int = 480,
    camera_width: int = 640,
    control_freq: int = 20,
    horizon: int = 700,
    controller_config: dict[str, Any] | None = None,
    initialization_noise: str | dict[str, Any] | None = None,
    initial_arm_qpos: np.ndarray | None = None,
    initial_gripper_qpos: np.ndarray | None = None,
    start_mode: str = "held",
) -> ConnectorInsertionEnv:
    """Construct the connector environment with reproducible defaults.

    Robot joint initialization noise is disabled by default. A supplied seed
    deterministically selects the soft-pad height and MuJoCo reset stream;
    benchmark callers sample fixture pose from their declared geometry stream.
    Callers can opt into robosuite's joint-noise model when testing reset
    robustness.
    """
    if camera_names is None:
        camera_names = ["insertion_front", "robot0_eye_in_hand"]
    if soft_pad_height is None:
        soft_pad_height = (
            0.5 * (connector_spec.soft_pad_height_min + connector_spec.soft_pad_height_max)
            if seed is None
            else sample_soft_pad_height(seed, spec=connector_spec)
        )
    return ConnectorInsertionEnv(
        robots="Panda",
        connector_spec=connector_spec,
        fixture_pose=fixture_pose,
        soft_pad_height=soft_pad_height,
        controller_configs=controller_config or make_connector_controller_config(),
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
        use_camera_obs=use_camera_obs,
        use_object_obs=False,
        camera_names=camera_names,
        camera_heights=camera_height,
        camera_widths=camera_width,
        control_freq=control_freq,
        horizon=horizon,
        initialization_noise=initialization_noise,
        initial_arm_qpos=initial_arm_qpos,
        initial_gripper_qpos=initial_gripper_qpos,
        start_mode=start_mode,
        seed=seed,
    )


def main() -> None:
    env = make_connector_env()
    try:
        obs = env.reset()
        print("ConnectorInsertionEnv OK")
        print("eef_pos:", obs["robot0_eef_pos"])
        print("spec:", env.connector_spec.to_dict())
        print("fixture:", env.fixture_pose)
        print("metrics:", env.insertion_metrics().to_dict())
        print("soft_pad:", env.soft_pad_state().to_dict())
        print("wrench_local:", env.wrench_sensor_local())
        print("cameras:", [env.sim.model.camera(i).name for i in range(env.sim.model.ncam)])
    finally:
        env.close()


if __name__ == "__main__":
    main()
