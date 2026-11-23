"""Quest teleoperation and synchronized visual / force data collection.

The process consumes calibrated ``TeleopTarget`` messages, drives the existing
world-frame OSC controller, records the action actually sent to MuJoCo plus the
500 Hz force telemetry, and publishes Agent view + wrist-camera feedback over
the shared ZMQ data plane.
"""

# MuJoCo chooses its OpenGL backend at import time.
# ruff: noqa: E402

from __future__ import annotations

import argparse
from dataclasses import dataclass
from dataclasses import replace
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import queue
import shutil
import signal
import threading
import time
from typing import Any

from forcevla_connector.runtime import configure_mujoco_gl

configure_mujoco_gl()

import cv2
from embodied_ops.teleop import STEP_SCHEMA
from embodied_ops.teleop import CartesianClutchMapper
from embodied_ops.teleop import TargetGuardResult
from embodied_ops.teleop import TeleopCommandName
from embodied_ops.teleop import TeleopEpisodeProvenance
from embodied_ops.teleop import TeleopFeedback
from embodied_ops.teleop import TeleopTarget
from embodied_ops.teleop import atomic_write_json
from embodied_ops.teleop import build_axis_map
from embodied_ops.teleop import build_episode_manifest
from embodied_ops.teleop import describe_artifact
from embodied_ops.teleop import matrix_to_quat_xyzw
from embodied_ops.teleop.zmq_transport import DEFAULT_COMMAND_ENDPOINT
from embodied_ops.teleop.zmq_transport import DEFAULT_FEEDBACK_ENDPOINT
from embodied_ops.teleop.zmq_transport import DEFAULT_TARGET_ENDPOINT
from embodied_ops.teleop.zmq_transport import TeleopCommandServer
from embodied_ops.teleop.zmq_transport import TeleopFeedbackPublisher
from embodied_ops.teleop.zmq_transport import TeleopTargetSubscriber
import mujoco
import numpy as np
import zmq

from forcevla_connector.camera_adapter import MAIN_CAMERA_NAME
from forcevla_connector.camera_adapter import TARGET_IMAGE_HWC
from forcevla_connector.camera_adapter import WRIST_CAMERA_NAME
from forcevla_connector.camera_adapter import ensure_image_shape
from forcevla_connector.environment import DEFAULT_GRASP_GRIPPER_QPOS
from forcevla_connector.environment import OPEN_GRIPPER_QPOS
from forcevla_connector.environment import OSC_ROTATION_OUTPUT_LIMIT
from forcevla_connector.environment import OSC_TRANSLATION_OUTPUT_LIMIT
from forcevla_connector.environment import make_connector_env
from forcevla_connector.telemetry import Hdf5TelemetryWriter
from forcevla_connector.telemetry import StepTelemetryBatch

# Arm home is raised 20 mm for the longer nose: the open fingers start clear
# of the connector, which rests in its own physical stand. Held-mode constants
# remain available to baseline callers and existing regression tests.
TELEOP_HELD_START_ARM_QPOS = np.asarray(
    [0.0, 0.45648654, 0.0, -2.55721295, 0.0, 3.14094809, 0.7853982],
    dtype=np.float64,
)
TELEOP_HELD_START_GRIPPER_QPOS = DEFAULT_GRASP_GRIPPER_QPOS.copy()
MAX_TRAINING_CAMERA_AGE_MS = 250.0


def matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    trace = float(np.trace(matrix))
    angle = float(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    if abs(np.pi - angle) < 1e-5:
        diagonal = np.maximum(0.0, (np.diag(matrix) + 1.0) * 0.5)
        axis = np.sqrt(diagonal)
        axis[0] = np.copysign(axis[0], matrix[2, 1] - matrix[1, 2])
        axis[1] = np.copysign(axis[1], matrix[0, 2] - matrix[2, 0])
        axis[2] = np.copysign(axis[2], matrix[1, 0] - matrix[0, 1])
        norm = np.linalg.norm(axis)
        return (axis / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0])) * angle
    axis = np.array(
        [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]],
        dtype=np.float64,
    ) / (2.0 * np.sin(angle))
    return axis * angle


def current_eef_rotation(env: Any) -> np.ndarray:
    site_id = env.robots[0].eef_site_id
    if isinstance(site_id, dict):
        site_id = site_id["right"]
    return np.asarray(env.sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()


def validate_control_contract(env: Any) -> None:
    """Fail fast if the runtime no longer matches the mapper's frame contract."""
    robot = env.robots[0]
    site_id = robot.eef_site_id
    if isinstance(site_id, dict):
        site_id = site_id["right"]
    site_name = env.sim.model.site_id2name(site_id)
    controller = robot.part_controllers["right"]
    failures = []
    if site_name != "gripper0_right_grip_site":
        failures.append(f"controlled EEF site is {site_name!r}")
    if controller.input_type != "delta":
        failures.append(f"OSC input_type is {controller.input_type!r}")
    if controller.input_ref_frame != "world":
        failures.append(f"OSC input_ref_frame is {controller.input_ref_frame!r}")
    if env.action_dim != 7:
        failures.append(f"action dimension is {env.action_dim}")
    if failures:
        raise RuntimeError("incompatible ForceVLA teleop control contract: " + "; ".join(failures))


@dataclass
class MappingResult:
    action: np.ndarray
    desired_position: np.ndarray
    desired_rotation: np.ndarray
    target_age_ms: float | None
    saturated: bool
    reason: str
    guard: TargetGuardResult


def should_record_control_step(
    target: TeleopTarget | None,
    mapping: MappingResult,
    *,
    force_hold: bool,
    episode_finished: bool,
) -> bool:
    """Record only fresh intervals enabled by the Quest clutch."""

    return bool(
        not episode_finished
        and not force_hold
        and target is not None
        and target.gate_open
        and target.tracking_valid
        and target.source_metadata.get("calibration_valid") is not False
        and mapping.reason == "active"
    )


def recording_start_error(
    target: TeleopTarget | None,
    *,
    guard_ready: bool,
    max_target_age_ms: float,
    received_ns: int | None = None,
) -> str | None:
    """Require live, calibrated input before an operator starts a take."""
    if target is None:
        return "Waiting for Quest"
    if not target.tracking_valid:
        return "Quest tracking is invalid"
    if target.source_metadata.get("calibration_valid") is False:
        return "Finish calibration first"
    if not target.gate_open:
        return "Quest is paused; enable streaming with B"
    input_ns = target.host_received_monotonic_ns or received_ns
    if input_ns is None or (time.monotonic_ns() - input_ns) / 1e6 > max_target_age_ms:
        return "Waiting for fresh Quest data"
    if not guard_ready:
        return "Wait for stable tracking"
    return None


def summarize_gripper_telemetry(batch: StepTelemetryBatch) -> dict[str, Any]:
    """Return an easy-to-consume final-substep view of lossless gripper data."""

    layout = batch.layout
    qpos_index_by_joint = {
        coordinate.joint_id: coordinate.index
        for coordinate in layout.qpos_coordinates
        if coordinate.joint_id in layout.finger_joint_ids
    }
    joint_positions = [
        float(batch.fields["qpos"][-1, qpos_index_by_joint[joint_id]]) for joint_id in layout.finger_joint_ids
    ]
    joint_velocities = [float(batch.fields["qvel"][-1, dof_id]) for dof_id in layout.finger_dof_ids]
    return {
        "joint_position_m": joint_positions,
        "joint_velocity_m_s": joint_velocities,
        "actuator_force_N": np.asarray(batch.fields["finger_actuator_force"][-1], dtype=float).tolist(),
        "generalized_drive_force_N": np.asarray(batch.fields["finger_qfrc_actuator"][-1], dtype=float).tolist(),
        "generalized_constraint_force_N": np.asarray(
            batch.fields["finger_qfrc_constraint"][-1],
            dtype=float,
        ).tolist(),
        "contact_force_world_N": np.asarray(
            batch.fields["finger_contact_force_world"][-1],
            dtype=float,
        ).tolist(),
        "inward_contact_force_N": np.asarray(
            batch.fields["finger_inward_contact_force"][-1],
            dtype=float,
        ).tolist(),
        "bilateral_grip_force_N": float(batch.fields["bilateral_grip_force"][-1]),
        "bilateral_grip_valid": bool(batch.fields["bilateral_grip_valid"][-1]),
    }


def soft_pad_diagnostics(env: Any) -> dict[str, float | bool | str]:
    """Return operator-facing pad truth in readable display units."""

    pad = env.soft_pad_state()
    metrics = env.insertion_metrics()
    return {
        "soft_pad_height_mm": pad.height * 1000.0,
        "soft_pad_rest_surface_depth_mm": pad.rest_surface_depth * 1000.0,
        "soft_pad_surface_depth_mm": pad.surface_depth * 1000.0,
        "soft_pad_compression_mm": pad.compression * 1000.0,
        "soft_pad_maximum_compression_mm": pad.maximum_compression * 1000.0,
        "soft_pad_compression_percent": pad.compression_fraction * 100.0,
        "soft_pad_compression_rate_mm_s": pad.compression_rate * 1000.0,
        "soft_pad_target_compression_mm": env.connector_spec.soft_pad_target_compression * 1000.0,
        "soft_pad_contact": pad.contact,
        "insertion_depth_mm": metrics.depth * 1000.0,
        "socket_cavity_depth_mm": env.connector_spec.cavity_depth * 1000.0,
        "soft_pad_compression_tolerance_mm": env.connector_spec.soft_pad_compression_tolerance * 1000.0,
        "insertion_lateral_error_mm": metrics.lateral_norm * 1000.0,
        "insertion_angle_error_deg": metrics.angle_deg,
        "task_success": env.task_success(),
        "pickup_completed": env.pickup_completed,
        "connector_physically_grasped": env.connector_is_grasped(),
        "task_start_mode": env.start_mode,
        "socket_interior_observation": "fixed_rgb_mask"
        if getattr(env.connector_spec, "mask_socket_interior", False)
        else "unmasked",
        **(env.contact_stop_diagnostics() if hasattr(env, "contact_stop_diagnostics") else {}),
    }


def insertion_wrench_diagnostics(env: Any, wrench: dict[str, float | bool]) -> dict[str, float]:
    """Resolve the display-tared world force relative to the socket, not the wrist."""
    _, rotation = env.socket_pose()
    force = np.array([wrench[f"force_{axis}_N"] for axis in "xyz"], dtype=float)
    local = np.asarray(rotation).T @ force
    return {
        "wrist_axial_load_N": float(abs(local[2])),
        "wrist_lateral_load_N": float(np.linalg.norm(local[:2])),
    }


class CanonicalOscMapper:
    """Convert the shared Cartesian clutch target into ForceVLA OSC actions."""

    def __init__(
        self,
        *,
        teleop_to_world: np.ndarray,
        position_scale: float,
        workspace_half_extent: np.ndarray,
        max_target_age_ms: float,
        orientation: bool,
        position_gain: float,
        rotation_gain: float,
        max_action: float = 1.0,
        max_action_delta: float = 0.5,
        recovery_frames: int = 6,
        max_input_gap_ms: float = 200.0,
        max_position_step_m: float = 0.06,
        max_position_speed_m_s: float = 3.0,
        position_deadband_m: float = 0.001,
        position_filter_tau_s: float = 0.02,
        max_target_speed_m_s: float = 0.8,
    ) -> None:
        self.position_gain = float(position_gain)
        self.rotation_gain = float(rotation_gain)
        self.max_action = float(max_action)
        self.max_action_delta = float(max_action_delta)
        if (
            min(
                self.position_gain,
                self.rotation_gain,
                self.max_action,
                self.max_action_delta,
            )
            <= 0
        ):
            raise ValueError("gains and action limits must be positive")
        self.cartesian = CartesianClutchMapper(
            teleop_to_world=np.asarray(teleop_to_world, dtype=np.float64).tolist(),
            position_scale=position_scale,
            workspace_half_extent=np.asarray(workspace_half_extent, dtype=np.float64).tolist(),
            orientation=orientation,
            max_target_age_ms=max_target_age_ms,
            recovery_frames=recovery_frames,
            max_input_gap_ms=max_input_gap_ms,
            max_position_step_m=max_position_step_m,
            max_position_speed_m_s=max_position_speed_m_s,
            position_deadband_m=position_deadband_m,
            position_filter_tau_s=position_filter_tau_s,
            max_target_speed_m_s=max_target_speed_m_s,
        )
        self.previous_position_action = np.zeros(3, dtype=np.float64)
        self.gripper_input_sign = 1.0
        self.cartesian.gripper = -1.0

    @property
    def force_hold(self) -> bool:
        return self.cartesian.force_hold

    @force_hold.setter
    def force_hold(self, value: bool) -> None:
        self.cartesian.force_hold = bool(value)

    @property
    def gripper(self) -> float:
        return self.cartesian.gripper

    @property
    def initial_eef_position(self) -> np.ndarray | None:
        value = self.cartesian.initial_eef_position
        return None if value is None else np.asarray(value, dtype=np.float64)

    def reset(self) -> None:
        self.cartesian.reset_clutch()
        self.previous_position_action.fill(0.0)

    def reset_episode(self, *, source_gripper: float = -1.0) -> None:
        """Open the new episode; the next source toggle closes the fingers."""

        self.cartesian.reset_episode()
        self.cartesian.gripper = -1.0
        self.gripper_input_sign = -1.0 if source_gripper > 0 else 1.0
        self.previous_position_action.fill(0.0)

    def action(
        self,
        target: TeleopTarget | None,
        *,
        target_received_monotonic_ns: int | None,
        eef_position: np.ndarray,
        eef_rotation: np.ndarray,
    ) -> MappingResult:
        current_position = np.asarray(eef_position, dtype=np.float64).reshape(3)
        current_rotation = np.asarray(eef_rotation, dtype=np.float64).reshape(3, 3)
        mapped_target = None if target is None else replace(target, gripper=target.gripper * self.gripper_input_sign)
        mapped = self.cartesian.update(
            mapped_target,
            target_received_monotonic_ns=target_received_monotonic_ns,
            eef_position=current_position.tolist(),
            eef_rotation=current_rotation.tolist(),
        )
        desired_position = np.asarray(mapped.desired_position, dtype=np.float64)
        desired_rotation = np.asarray(mapped.desired_rotation, dtype=np.float64)
        if mapped.reason != "active":
            self.previous_position_action.fill(0.0)
            return MappingResult(
                action=np.asarray(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mapped.gripper],
                    dtype=np.float64,
                ),
                desired_position=current_position.copy(),
                desired_rotation=current_rotation.copy(),
                target_age_ms=mapped.target_age_ms,
                saturated=False,
                reason=mapped.reason,
                guard=mapped.guard,
            )
        position_error = (desired_position - current_position) * self.position_gain
        position_action = position_error / OSC_TRANSLATION_OUTPUT_LIMIT
        rotation_error = matrix_to_rotvec(desired_rotation @ current_rotation.T)
        rotation_action = rotation_error * self.rotation_gain / OSC_ROTATION_OUTPUT_LIMIT
        action = np.concatenate((position_action, rotation_action, [mapped.gripper]))
        clipped = np.concatenate(
            (
                np.clip(action[:6], -self.max_action, self.max_action),
                np.clip(action[6:], -1.0, 1.0),
            )
        )
        action_delta = clipped[:3] - self.previous_position_action
        action_delta_norm = float(np.linalg.norm(action_delta))
        saturated = mapped.saturated
        if action_delta_norm > self.max_action_delta:
            clipped[:3] = self.previous_position_action + action_delta * (self.max_action_delta / action_delta_norm)
            saturated = True
        self.previous_position_action = clipped[:3].copy()
        saturated = saturated or not np.allclose(action[:6], clipped[:6], atol=1e-10)
        return MappingResult(
            clipped,
            desired_position,
            desired_rotation,
            mapped.target_age_ms,
            saturated,
            "active",
            mapped.guard,
        )


class DisplayWrench:
    """Zero and summarize high-rate wrist wrench samples for the live UI."""

    def __init__(self, calibration_steps: int = 5) -> None:
        if calibration_steps <= 0:
            raise ValueError("calibration_steps must be positive")
        self.calibration_steps = int(calibration_steps)
        self.reset()

    def reset(self) -> None:
        self._bias_sum = np.zeros(6, dtype=np.float64)
        self._bias_count = 0
        self._bias = np.zeros(6, dtype=np.float64)

    def update(self, samples: Any) -> dict[str, float | bool]:
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != 6 or samples.shape[0] == 0:
            raise ValueError("wrist wrench samples must have shape (N, 6)")
        mean = samples.mean(axis=0)
        if self._bias_count < self.calibration_steps:
            self._bias_sum += mean
            self._bias_count += 1
            self._bias = self._bias_sum / self._bias_count
        zeroed = mean - self._bias
        return {
            "force_x_N": float(zeroed[0]),
            "force_y_N": float(zeroed[1]),
            "force_z_N": float(zeroed[2]),
            "force_norm_N": float(np.linalg.norm(zeroed[:3])),
            "torque_x_Nm": float(zeroed[3]),
            "torque_y_Nm": float(zeroed[4]),
            "torque_z_Nm": float(zeroed[5]),
            "torque_norm_Nm": float(np.linalg.norm(zeroed[3:])),
            "wrench_bias_ready": self._bias_count >= self.calibration_steps,
        }


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, payload = cv2.imencode(
        ".jpg",
        cv2.cvtColor(np.asarray(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok:
        raise RuntimeError("OpenCV could not encode dashboard JPEG")
    return payload.tobytes()


@dataclass(frozen=True)
class CameraRenderResult:
    """One exact pre-action MuJoCo snapshot and its two encoded camera views."""

    frame_index: int
    snapshot_monotonic_ns: int
    snapshot_unix_ns: int
    agent_view: np.ndarray
    wrist: np.ndarray
    agent_view_jpeg: bytes
    wrist_jpeg: bytes
    snapshot_copy_ms: float
    queue_wait_ms: float
    render_ms: float
    jpeg_ms: float


@dataclass(frozen=True)
class _CameraProcessRequest:
    request_id: int
    frame_index: int
    snapshot_monotonic_ns: int
    snapshot_unix_ns: int
    snapshot_copy_ms: float
    simulation_time: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray


@dataclass(frozen=True)
class _CameraProcessResponse:
    request_id: int
    result: CameraRenderResult | None = None
    error: str | None = None


@dataclass(frozen=True)
class _EpisodeWrite:
    """Immutable payload handed from the control loop to the disk writer."""

    camera: CameraRenderResult
    row: dict[str, Any]
    batch: StepTelemetryBatch
    action: np.ndarray
    reward: float
    done: bool


def _replace_queue_item(target_queue: Any, item: Any) -> int:
    """Best-effort latest-only put; never stall or fail the control process."""

    try:
        target_queue.put_nowait(item)
        return 0
    except queue.Full:
        try:
            target_queue.get_nowait()
        except queue.Empty:
            # multiprocessing.Queue updates its semaphore before the feeder
            # pipe is necessarily readable. In that short window a producer
            # can observe Full and then Empty; dropping this new item is the
            # only genuinely non-blocking behavior.
            return 1
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            # A concurrent feeder/consumer transition may make the queue full
            # again. The previous or next snapshot remains usable.
            return 1
        return 1


def collection_scene_option(model: Any) -> Any:
    """Show appearance meshes without overlapping collision-debug geometry.

    This model belongs only to the camera worker. Pad cells and the pickup
    stand have a single physical/visual geom, so keep their actual surfaces.
    """
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        if name.startswith(("socket_soft_pad_surface_", "pickup_stand_")):
            model.geom_group[geom_id] = 2
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    option.geomgroup[1] = 1
    option.geomgroup[2] = 1
    return option


def _camera_process_main(
    model_xml: str,
    requests: Any,
    responses: Any,
    camera_names: tuple[str, str] = (MAIN_CAMERA_NAME, WRIST_CAMERA_NAME),
) -> None:
    """Own all OpenGL work in a process isolated from robot control."""

    # The parent converts Ctrl-C into an orderly shutdown and sends this worker
    # a sentinel. Ignoring the terminal SIGINT avoids a misleading child
    # traceback during a normal operator stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    scene_option = collection_scene_option(model)
    height, width = TARGET_IMAGE_HWC[:2]
    gl_context: Any | None = None
    renderer: Any | None = None
    try:
        gl_context = mujoco.GLContext(width, height)
        gl_context.make_current()
        renderer = mujoco.Renderer(model, height=height, width=width)
        while (request := requests.get()) is not None:
            try:
                render_started_ns = time.monotonic_ns()
                data.time = request.simulation_time
                for name in (
                    "qpos",
                    "qvel",
                    "act",
                    "ctrl",
                    "mocap_pos",
                    "mocap_quat",
                ):
                    destination = getattr(data, name)
                    source = getattr(request, name)
                    if destination.size:
                        destination[...] = source
                mujoco.mj_forward(model, data)
                frames = []
                for camera_name in camera_names:
                    renderer.update_scene(data, camera=camera_name, scene_option=scene_option)
                    frame = np.array(renderer.render(), dtype=np.uint8, order="C", copy=True)
                    frames.append(ensure_image_shape(frame))
                rendered_ns = time.monotonic_ns()
                agent_view_jpeg = encode_jpeg(frames[0])
                wrist_jpeg = encode_jpeg(frames[1])
                encoded_ns = time.monotonic_ns()
                response = _CameraProcessResponse(
                    request_id=request.request_id,
                    result=CameraRenderResult(
                        frame_index=request.frame_index,
                        snapshot_monotonic_ns=request.snapshot_monotonic_ns,
                        snapshot_unix_ns=request.snapshot_unix_ns,
                        agent_view=frames[0],
                        wrist=frames[1],
                        agent_view_jpeg=agent_view_jpeg,
                        wrist_jpeg=wrist_jpeg,
                        snapshot_copy_ms=request.snapshot_copy_ms,
                        queue_wait_ms=(render_started_ns - request.snapshot_monotonic_ns) / 1e6,
                        render_ms=(rendered_ns - render_started_ns) / 1e6,
                        jpeg_ms=(encoded_ns - rendered_ns) / 1e6,
                    ),
                )
            except Exception as exc:
                response = _CameraProcessResponse(
                    request_id=request.request_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
            _replace_queue_item(responses, response)
    finally:
        if renderer is not None:
            renderer.close()
        if gl_context is not None:
            gl_context.free()


class TeleopCameraRenderer:
    """Latest-only camera renderer isolated from the 20 Hz control process."""

    def __init__(self, env: Any, *, camera_names: tuple[str, str] = (MAIN_CAMERA_NAME, WRIST_CAMERA_NAME)) -> None:
        self.env = env
        self.camera_names = camera_names
        self.context = mp.get_context("spawn")
        self.next_request_id = 0
        self.closed = False
        self.sim: Any | None = None
        self.model_xml: str | None = None
        self.requests: Any = None
        self.responses: Any = None
        self.process: Any = None
        self._start_worker(env.sim)

    def _start_worker(self, sim: Any, *, model_xml: str | None = None) -> None:
        self.sim = sim
        self.model_xml = sim.model.get_xml() if model_xml is None else model_xml
        self.requests = self.context.Queue(maxsize=1)
        self.responses = self.context.Queue(maxsize=2)
        self.process = self.context.Process(
            target=_camera_process_main,
            args=(self.model_xml, self.requests, self.responses, self.camera_names),
            name="quest-camera-renderer",
            daemon=True,
        )
        self.process.start()

    def _stop_worker(self) -> None:
        _replace_queue_item(self.requests, None)
        self.process.join(timeout=3.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        self.requests.close()
        self.responses.close()

    def _rebind_if_needed(self) -> None:
        if self.env.sim is self.sim:
            return
        # robosuite's hard reset replaces the MjSim wrapper even when the model
        # is unchanged. The renderer process owns an independent MjData and can
        # consume snapshots from the replacement sim directly, so restarting
        # OpenGL here would only create a multi-second control outage.
        replacement = self.env.sim
        replacement_xml = replacement.model.get_xml()
        if replacement_xml == self.model_xml:
            self.sim = replacement
            return
        self._stop_worker()
        self._start_worker(replacement, model_xml=replacement_xml)

    def _snapshot(self, frame_index: int) -> _CameraProcessRequest:
        if self.closed:
            raise RuntimeError("camera renderer is closed")
        self._rebind_if_needed()
        assert self.sim is not None
        data = getattr(self.sim.data, "_data", self.sim.data)
        copy_started_ns = time.monotonic_ns()
        values = {
            name: np.array(getattr(data, name), copy=True)
            for name in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")
        }
        snapshot_monotonic_ns = time.monotonic_ns()
        request = _CameraProcessRequest(
            request_id=self.next_request_id,
            frame_index=frame_index,
            snapshot_monotonic_ns=snapshot_monotonic_ns,
            snapshot_unix_ns=time.time_ns(),
            snapshot_copy_ms=(snapshot_monotonic_ns - copy_started_ns) / 1e6,
            simulation_time=float(data.time),
            **values,
        )
        self.next_request_id += 1
        return request

    def submit_latest(self, frame_index: int) -> int:
        """Submit a snapshot without blocking and return replacements made."""

        request = self._snapshot(frame_index)
        if not self.process.is_alive():
            raise RuntimeError("camera renderer process exited")
        return _replace_queue_item(self.requests, request)

    def wait_for_first(self, frame_index: int, timeout: float) -> CameraRenderResult:
        request = self._snapshot(frame_index)
        self.requests.put(request)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("camera renderer did not produce its first frame")
            try:
                response = self.responses.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError("camera renderer process exited during startup") from None
                continue
            if response.error:
                raise RuntimeError(f"camera renderer failed: {response.error}")
            if response.request_id == request.request_id and response.result is not None:
                return response.result

    def take_latest(
        self,
        *,
        wait_timeout_s: float = 0.0,
    ) -> tuple[CameraRenderResult | None, int]:
        """Return the newest response, optionally waiting once for one result."""

        latest = None
        errors = 0
        if wait_timeout_s > 0:
            try:
                response = self.responses.get(timeout=wait_timeout_s)
            except queue.Empty:
                return None, 0
            if response.error:
                errors += 1
            elif response.result is not None:
                latest = response.result
        while True:
            try:
                response = self.responses.get_nowait()
            except queue.Empty:
                return latest, errors
            if response.error:
                errors += 1
            elif response.result is not None:
                latest = response.result

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop_worker()


class EpisodeRecorder:
    """Write one committed, action-aligned canonical teleoperation episode."""

    def __init__(self, root: Path, env: Any, *, fps: int, metadata: dict[str, Any]) -> None:
        timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        self.output_dir = root / f"connector-{timestamp}"
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.steps_partial = self.output_dir / "steps.partial.jsonl"
        self.steps_final = self.output_dir / "steps.jsonl"
        self.steps_file = self.steps_partial.open("w", encoding="utf-8")
        self.video_paths = {
            "agent_view": self.output_dir / "agent_view.partial.mp4",
            "wrist_camera": self.output_dir / "wrist_camera.partial.mp4",
        }
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.videos = {
            name: cv2.VideoWriter(str(path), fourcc, float(fps), (640, 480)) for name, path in self.video_paths.items()
        }
        if not all(writer.isOpened() for writer in self.videos.values()):
            self.steps_file.close()
            for writer in self.videos.values():
                writer.release()
            shutil.rmtree(self.output_dir)
            raise RuntimeError("could not open synchronized MP4 writers")
        self.telemetry = Hdf5TelemetryWriter(
            self.output_dir / "force_telemetry.h5",
            env.telemetry_layout(),
            metadata={
                **metadata,
                "camera_semantics": "latest_completed_pre_action_snapshot",
                "video_fps": fps,
            },
            allocation_block_rows=512,
        )
        self.telemetry.begin_episode(metadata)
        self.frame_count = 0
        self.provenance = TeleopEpisodeProvenance()
        self.task_outcome: dict[str, Any] = {}
        self.camera_frame_mismatches = 0
        self.camera_stale_samples = 0
        self.max_camera_age_ms = 0.0
        self.metadata = dict(metadata)
        self.episode_id = str(metadata["episode_id"])
        self._pending_row: dict[str, Any] | None = None
        self._pending_camera: CameraRenderResult | None = None
        self._write_queue: queue.Queue[_EpisodeWrite | None] = queue.Queue(maxsize=32)
        self._writer_error: BaseException | None = None
        self._writer_thread = threading.Thread(
            target=self._write_loop,
            name="forcevla-episode-writer",
            daemon=True,
        )
        self._writer_thread.start()
        self.closed = False

    @property
    def pending_writes(self) -> int:
        return self._write_queue.qsize()

    def _write_loop(self) -> None:
        while True:
            item = self._write_queue.get()
            try:
                if item is None:
                    return
                if self._writer_error is not None:
                    continue
                for name, frame in (
                    ("agent_view", item.camera.agent_view),
                    ("wrist_camera", item.camera.wrist),
                ):
                    self.videos[name].write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                self.telemetry.append_control_step(
                    item.batch,
                    action=item.action,
                    reward=item.reward,
                    done=item.done,
                    phase="canonical_teleop",
                )
                self.steps_file.write(json.dumps(item.row, separators=(",", ":"), allow_nan=False) + "\n")
            except BaseException as exc:  # keep draining so shutdown cannot deadlock
                self._writer_error = exc
            finally:
                self._write_queue.task_done()

    def _raise_writer_error(self) -> None:
        if self._writer_error is not None:
            raise RuntimeError("episode writer failed") from self._writer_error

    def _finish_pending_writes(self) -> None:
        self._write_queue.join()
        self._write_queue.put(None)
        self._write_queue.join()
        self._writer_thread.join()
        self._raise_writer_error()

    def capture_pre_action(
        self,
        *,
        camera: CameraRenderResult,
        teleop_frame_index: int,
        action_monotonic_ns: int,
        action_unix_ns: int,
        target: TeleopTarget | None,
        action: np.ndarray,
        mapping: MappingResult,
        eef_position: np.ndarray,
        eef_rotation: np.ndarray,
        gripper_joint_position: np.ndarray,
        gripper_joint_velocity: np.ndarray,
    ) -> None:
        self._raise_writer_error()
        if self._pending_row is not None:
            raise RuntimeError("previous recording step has no post-action result")
        self.provenance.observe(target)
        camera_age_ms = max(
            0.0,
            (action_monotonic_ns - camera.snapshot_monotonic_ns) / 1e6,
        )
        self.max_camera_age_ms = max(self.max_camera_age_ms, camera_age_ms)
        if camera.frame_index != teleop_frame_index:
            self.camera_frame_mismatches += 1
        if camera_age_ms > MAX_TRAINING_CAMERA_AGE_MS:
            self.camera_stale_samples += 1
        self._pending_camera = camera
        self._pending_row = {
            "schema_version": STEP_SCHEMA,
            "backend": "forcevla_mujoco",
            "episode_id": self.episode_id,
            "frame_index": self.frame_count,
            "timestamps": {
                "action_monotonic_ns": action_monotonic_ns,
                "action_unix_ns": action_unix_ns,
            },
            "target": None if target is None else target.to_dict(),
            "native_action": {
                "interface": "robosuite_osc_pose_delta_world_with_gripper",
                "values": np.asarray(action, dtype=float).tolist(),
            },
            "robot_state": {
                "eef_position_m": np.asarray(eef_position, dtype=float).tolist(),
                "eef_orientation_xyzw": matrix_to_quat_xyzw(eef_rotation),
                "gripper_joint_position_m": np.asarray(gripper_joint_position, dtype=float).tolist(),
                "gripper_joint_velocity_m_s": np.asarray(gripper_joint_velocity, dtype=float).tolist(),
            },
            "desired_eef_pose": {
                "position_m": mapping.desired_position.tolist(),
                "orientation_xyzw": matrix_to_quat_xyzw(mapping.desired_rotation),
            },
            "control": {
                "target_age_ms": mapping.target_age_ms,
                "workspace_or_action_saturated": mapping.saturated,
                "mapping_reason": mapping.reason,
                "guard": mapping.guard.diagnostics(),
            },
            "cameras": {
                "agent_view": {"video_frame_index": self.frame_count},
                "wrist_camera": {"video_frame_index": self.frame_count},
                "source_control_frame_index": camera.frame_index,
                "requested_control_frame_index": teleop_frame_index,
                "snapshot_monotonic_ns": camera.snapshot_monotonic_ns,
                "snapshot_unix_ns": camera.snapshot_unix_ns,
                "age_at_action_ms": camera_age_ms,
                "timing_ms": {
                    "snapshot_copy": camera.snapshot_copy_ms,
                    "queue_wait": camera.queue_wait_ms,
                    "render": camera.render_ms,
                    "jpeg": camera.jpeg_ms,
                },
            },
            "task_diagnostics": {},
        }

    def capture_post_action(self, *, env: Any, action: np.ndarray, reward: float, done: bool) -> None:
        self._raise_writer_error()
        batch = env.take_last_step_telemetry()
        if batch is None:
            raise RuntimeError("environment did not expose physics telemetry")
        if self._pending_row is None or self._pending_camera is None:
            raise RuntimeError("post-action result has no matching pre-action sample")
        gripper_telemetry = summarize_gripper_telemetry(batch)
        self._pending_row["gripper_telemetry"] = gripper_telemetry
        self._pending_row["task_diagnostics"] = {
            "reward": float(reward),
            "done": bool(done),
            "insertion_metrics": env.insertion_metrics().to_dict(),
            "soft_pad_state": env.soft_pad_state().to_dict(),
            "connector_physically_grasped": gripper_telemetry["bilateral_grip_valid"],
            "pickup_completed": env.pickup_completed,
            "task_success": env.task_success(),
            **(env.contact_stop_diagnostics() if hasattr(env, "contact_stop_diagnostics") else {}),
        }
        self.task_outcome = dict(self._pending_row["task_diagnostics"])
        self._write_queue.put(
            _EpisodeWrite(
                camera=self._pending_camera,
                row=self._pending_row,
                batch=batch,
                action=np.asarray(action, dtype=np.float64).copy(),
                reward=float(reward),
                done=bool(done),
            )
        )
        self._pending_row = None
        self._pending_camera = None
        self.frame_count += 1

    def close(
        self,
        *,
        operator_disposition: str,
        reason: str,
        training_eligible: bool,
    ) -> Path:
        if self.closed:
            return self.output_dir
        if self._pending_row is not None:
            raise RuntimeError("cannot finalize a recording with an incomplete action")
        try:
            self._finish_pending_writes()
        except BaseException:
            self.steps_file.close()
            for writer in self.videos.values():
                writer.release()
            self.telemetry.close(complete=False)
            self.closed = True
            raise
        self.steps_file.flush()
        self.steps_file.close()
        for writer in self.videos.values():
            writer.release()
        telemetry_path = self.telemetry.close(complete=True)
        self.steps_partial.replace(self.steps_final)
        final_videos: dict[str, Path] = {}
        for name, partial in self.video_paths.items():
            final = self.output_dir / f"{name}.mp4"
            partial.replace(final)
            final_videos[name] = final
        artifacts = {
            "steps": describe_artifact(
                self.steps_final,
                relative_to=self.output_dir,
                media_type="application/x-ndjson",
                sample_count=self.frame_count,
            ),
            "force_telemetry": describe_artifact(
                Path(telemetry_path),
                relative_to=self.output_dir,
                media_type="application/x-hdf5",
                sample_count=self.frame_count,
            ),
            **{
                name: describe_artifact(
                    path,
                    relative_to=self.output_dir,
                    media_type="video/mp4",
                    sample_count=self.frame_count,
                )
                for name, path in final_videos.items()
            },
        }
        provenance_issues = self.provenance.eligibility_issues()
        manifest = build_episode_manifest(
            backend="forcevla_mujoco",
            episode_id=self.episode_id,
            step_count=self.frame_count,
            operator_disposition=operator_disposition,
            termination_reason=reason,
            training_eligible=bool(training_eligible and not provenance_issues and self.camera_stale_samples == 0),
            artifacts=artifacts,
            metadata={
                **self.metadata,
                "source_provenance": self.provenance.to_dict(),
                "training_eligibility_requested": bool(training_eligible),
                "task_outcome": self.task_outcome,
                "camera_alignment": {
                    "semantics": "latest_completed_pre_action_snapshot",
                    "frame_mismatches": self.camera_frame_mismatches,
                    "stale_sample_count": self.camera_stale_samples,
                    "maximum_training_age_ms": MAX_TRAINING_CAMERA_AGE_MS,
                    "max_age_at_action_ms": self.max_camera_age_ms,
                },
            },
        )
        atomic_write_json(self.output_dir / "manifest.json", manifest)
        self.closed = True
        return self.output_dir

    def discard(self) -> Path:
        """Close recoverably, then remove the explicitly discarded take."""

        if self.closed:
            return self.output_dir
        writer_error: BaseException | None = None
        try:
            self._finish_pending_writes()
        except BaseException as exc:
            writer_error = exc
        finally:
            self.steps_file.close()
            for writer in self.videos.values():
                writer.release()
            self.telemetry.close(complete=False)
            self.closed = True
        output = self.output_dir
        shutil.rmtree(output)
        if writer_error is not None:
            raise writer_error
        return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-endpoint", default=DEFAULT_TARGET_ENDPOINT)
    parser.add_argument("--feedback-endpoint", default=DEFAULT_FEEDBACK_ENDPOINT)
    parser.add_argument("--command-endpoint", default=DEFAULT_COMMAND_ENDPOINT)
    parser.add_argument("--right-axis", choices=("+x", "-x", "+y", "-y", "+z", "-z"), default="-y")
    parser.add_argument("--forward-axis", choices=("+x", "-x", "+y", "-y", "+z", "-z"), default="+x")
    parser.add_argument("--up-axis", choices=("+x", "-x", "+y", "-y", "+z", "-z"), default="+z")
    parser.add_argument(
        "--position-scale",
        type=float,
        default=1.6,
        help="Robot translation per calibrated controller translation (default: 1.6).",
    )
    parser.add_argument("--workspace-half-extent", type=float, nargs=3, default=(0.30, 0.30, 0.22))
    parser.add_argument("--max-target-age-ms", type=float, default=250.0)
    parser.add_argument("--position-gain", type=float, default=1.5)
    parser.add_argument("--rotation-gain", type=float, default=1.0)
    parser.add_argument("--max-action", type=float, default=1.0)
    parser.add_argument("--max-action-delta", type=float, default=1.0)
    parser.add_argument("--recovery-frames", type=int, default=6)
    parser.add_argument("--max-input-gap-ms", type=float, default=200.0)
    parser.add_argument("--max-position-step-m", type=float, default=0.06)
    parser.add_argument("--max-position-speed-m-s", type=float, default=3.0)
    parser.add_argument("--position-deadband-m", type=float, default=0.001)
    parser.add_argument("--position-filter-tau-s", type=float, default=0.01)
    parser.add_argument("--max-target-speed-m-s", type=float, default=1.2)
    parser.add_argument(
        "--orientation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Map controller orientation (enabled by default).",
    )
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--recovery-id", default="")
    parser.add_argument("--recording-root", type=Path, default=Path("forcevla_connector/recordings"))
    parser.add_argument(
        "--scene-seed",
        type=int,
        default=0,
        help="Base seed; Previous/Next select deterministic seed + episode index.",
    )
    parser.add_argument("--command-max-age-ms", type=float, default=5_000.0)
    parser.add_argument(
        "--episode-max-steps",
        type=int,
        default=0,
        help="Optional episode timeout; zero waits for an explicit Foxglove episode command.",
    )
    parser.add_argument("--max-steps", type=int, default=0, help="Zero runs until interrupted.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.episode_max_steps < 0 or args.max_steps < 0:
        raise ValueError("step limits must be non-negative")
    if args.fps <= 0 or args.command_max_age_ms <= 0:
        raise ValueError("--fps and --command-max-age-ms must be positive")
    context = zmq.Context()
    targets = TeleopTargetSubscriber(context=context, endpoint=args.target_endpoint)
    feedback = TeleopFeedbackPublisher(context, args.feedback_endpoint)
    commands = TeleopCommandServer(context, args.command_endpoint)

    def make_environment(index: int) -> Any:
        candidate = make_connector_env(
            seed=args.scene_seed + index,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            camera_height=480,
            camera_width=640,
            control_freq=args.fps,
            horizon=(args.episode_max_steps if args.episode_max_steps > 0 else 2_147_483_647),
            initialization_noise=None,
            initial_arm_qpos=TELEOP_HELD_START_ARM_QPOS,
            initial_gripper_qpos=OPEN_GRIPPER_QPOS,
            start_mode="pickup",
        )
        candidate.set_full_telemetry_capture(enabled=False)
        return candidate

    env = make_environment(0)
    validate_control_contract(env)
    mapper = CanonicalOscMapper(
        teleop_to_world=np.asarray(build_axis_map(args.right_axis, args.forward_axis, args.up_axis)),
        position_scale=args.position_scale,
        workspace_half_extent=np.asarray(args.workspace_half_extent),
        max_target_age_ms=args.max_target_age_ms,
        orientation=args.orientation,
        position_gain=args.position_gain,
        rotation_gain=args.rotation_gain,
        max_action=args.max_action,
        max_action_delta=args.max_action_delta,
        recovery_frames=args.recovery_frames,
        max_input_gap_ms=args.max_input_gap_ms,
        max_position_step_m=args.max_position_step_m,
        max_position_speed_m_s=args.max_position_speed_m_s,
        position_deadband_m=args.position_deadband_m,
        position_filter_tau_s=args.position_filter_tau_s,
        max_target_speed_m_s=args.max_target_speed_m_s,
    )
    mapper.force_hold = True
    stop = False
    recovery_preparing = False
    recorder: EpisodeRecorder | None = None
    episode_index = 0
    frame_index = 0
    latest_target: TeleopTarget | None = None
    latest_target_received_ns: int | None = None
    episode_finished = False
    episode_finish_reason: str | None = None
    camera_renderer: TeleopCameraRenderer | None = None
    latest_camera: CameraRenderResult | None = None
    camera_requests_dropped = 0
    camera_errors = 0
    previous_loop_started_ns: int | None = None
    previous_loop_work_ms: float | None = None
    last_slow_loop_log_ns = 0
    control_period_ns = round(1e9 / args.fps)
    display_wrench = DisplayWrench()
    next_control_deadline_ns: int | None = None
    last_guard_event: tuple[str, str] | None = None

    def handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    def start_recording() -> None:
        nonlocal recorder
        if recorder is None:
            # Bind this take to the current hand pose, not preview motion or
            # the previous scene's clutch. Recheck tracking before recording.
            mapper.reset_episode(source_gripper=-1.0 if latest_target is None else latest_target.gripper)
            recorder = EpisodeRecorder(
                args.recording_root,
                env,
                fps=args.fps,
                metadata={
                    "source": "canonical_teleop_target",
                    "backend": "forcevla_mujoco",
                    "episode_id": f"connector-{episode_index}",
                    "episode_index": episode_index,
                    "scene_seed": args.scene_seed + episode_index,
                    "target_endpoint": args.target_endpoint,
                    "axis_mapping": [args.right_axis, args.forward_axis, args.up_axis],
                    "position_scale": args.position_scale,
                    "max_target_age_ms": args.max_target_age_ms,
                    "recovery_frames": args.recovery_frames,
                    "max_position_step_m": args.max_position_step_m,
                    "max_target_speed_m_s": args.max_target_speed_m_s,
                    "orientation": args.orientation,
                    "connector_spec": env.connector_spec.to_dict(),
                    "grasp_mode": "independent_free_body_with_bilateral_finger_contact",
                    "task_start_mode": env.start_mode,
                    "socket_interior_observation": "fixed_rgb_mask"
                    if getattr(env.connector_spec, "mask_socket_interior", False)
                    else "unmasked",
                    **(env.contact_stop_diagnostics() if hasattr(env, "contact_stop_diagnostics") else {}),
                    "collection_workflow": "manual_start_save_next_discard_reset/v3",
                    "gripper_input_sign": mapper.gripper_input_sign,
                },
            )
            mapper.force_hold = False
            env.set_full_telemetry_capture(enabled=True)
            print(f"Recording started: {recorder.output_dir}", flush=True)

    def finalize_recording(
        *,
        disposition: str,
        reason: str,
        training_eligible: bool,
    ) -> None:
        nonlocal recorder
        if recorder is not None:
            output = recorder.close(
                operator_disposition=disposition,
                reason=reason,
                training_eligible=training_eligible,
            )
            print(f"Recording {disposition}: {output}", flush=True)
            recorder = None
            env.set_full_telemetry_capture(enabled=False)

    def discard_recording() -> None:
        nonlocal recorder
        if recorder is not None:
            output = recorder.discard()
            recorder = None
            env.set_full_telemetry_capture(enabled=False)
            print(f"Recording discarded and removed: {output}", flush=True)

    def load_episode(delta: int, *, disposition: str = "interrupted") -> tuple[bool, str]:
        nonlocal env, observation, camera_renderer, latest_camera
        nonlocal episode_index, frame_index, episode_finished, episode_finish_reason
        new_index = max(0, episode_index + delta)
        if delta < 0 and new_index == episode_index:
            return False, "already at the first episode"
        candidate = make_environment(new_index)
        candidate_renderer: TeleopCameraRenderer | None = None
        try:
            validate_control_contract(candidate)
            candidate_observation = candidate.reset()
            candidate_renderer = TeleopCameraRenderer(candidate)
            candidate_camera = candidate_renderer.wait_for_first(0, timeout=15.0)
        except Exception:
            if candidate_renderer is not None:
                candidate_renderer.close()
            candidate.close()
            raise
        # Prepare the replacement before closing the current take. A failed
        # scene/camera initialization must never discard the operator's data.
        try:
            if disposition == "discarded":
                discard_recording()
            else:
                finalize_recording(
                    disposition=disposition,
                    reason="operator_save_next"
                    if disposition == "saved"
                    else {
                        -1: "operator_previous_episode",
                        0: "operator_reset",
                        1: "operator_next_episode",
                    }[delta],
                    training_eligible=disposition == "saved",
                )
        except Exception:
            candidate_renderer.close()
            candidate.close()
            raise
        assert camera_renderer is not None
        camera_renderer.close()
        env.close()
        env = candidate
        camera_renderer = candidate_renderer
        observation = candidate_observation
        latest_camera = candidate_camera
        episode_index = new_index
        frame_index = 0
        episode_finished = False
        episode_finish_reason = None
        mapper.reset_episode(source_gripper=-1.0 if latest_target is None else latest_target.gripper)
        mapper.force_hold = True
        display_wrench.reset()
        return True, f"{disposition}; scene {episode_index} ready. Click Start Recording."

    def apply_command(name: str, arguments: dict[str, object] | None = None) -> tuple[bool, bool, str]:
        nonlocal recovery_preparing
        if recovery_preparing and name != TeleopCommandName.HOLD.value:
            return True, False, "Session recovery in progress"
        if name == TeleopCommandName.HOLD.value:
            mapper.force_hold = True
            mapper.reset()
            if arguments and arguments.get("prepare_recovery") is True:
                finalize_recording(
                    disposition="interrupted", reason="operator_recover_session", training_eligible=False
                )
                recovery_preparing = True
                return True, True, "Take preserved; ready to restart"
        elif name == TeleopCommandName.RESUME.value:
            if recorder is None:
                return True, False, "Click Start Recording to begin this scene"
            if episode_finished:
                return True, False, "episode finished; choose Reset, Next, or Previous"
            mapper.force_hold = False
            mapper.reset()
        elif name == TeleopCommandName.RESET_EPISODE.value:
            applied, message = load_episode(0, disposition="discarded")
            return True, applied, message
        elif name == TeleopCommandName.NEXT_EPISODE.value:
            applied, message = load_episode(1, disposition="saved")
            return True, applied, message
        elif name == TeleopCommandName.PREVIOUS_EPISODE.value:
            applied, message = load_episode(-1)
            return True, applied, message
        elif name == TeleopCommandName.START_RECORDING.value:
            if episode_finished:
                return True, False, "episode finished; load an episode before recording"
            if recorder is not None:
                return True, False, "recording is already active"
            error = recording_start_error(
                latest_target,
                guard_ready=mapper.cartesian.guard.ready,
                max_target_age_ms=args.max_target_age_ms,
                received_ns=latest_target_received_ns,
            )
            if error:
                return True, False, error
            start_recording()
        elif name == TeleopCommandName.STOP_RECORDING.value:
            # Legacy Save and Next are aliases of the same atomic boundary.
            applied, message = load_episode(1, disposition="saved")
            return True, applied, message
        elif name == TeleopCommandName.DISCARD_RECORDING.value:
            applied, message = load_episode(0, disposition="discarded")
            return True, applied, message
        else:
            return False, False, f"unsupported command: {name}"
        return True, True, "command applied"

    try:
        observation = env.reset()
        camera_renderer = TeleopCameraRenderer(env)
        # Pay the first-render cost once before entering the real-time loop.
        # Every subsequent control step uses the newest completed camera frame
        # without waiting for rendering.
        latest_camera = camera_renderer.wait_for_first(frame_index, timeout=15.0)
        if args.record:
            start_recording()
        print("ForceVLA Quest teleop ready; waiting for a fresh gated target.", flush=True)
        while not stop and (args.max_steps <= 0 or frame_index < args.max_steps):
            if next_control_deadline_ns is not None:
                remaining_ns = next_control_deadline_ns - time.monotonic_ns()
                if remaining_ns > 0:
                    time.sleep(remaining_ns / 1e9)
            started_ns = time.monotonic_ns()
            if next_control_deadline_ns is None or started_ns - next_control_deadline_ns > control_period_ns:
                next_control_deadline_ns = started_ns
            next_control_deadline_ns += control_period_ns
            loop_period_ms = None if previous_loop_started_ns is None else (started_ns - previous_loop_started_ns) / 1e6
            previous_loop_started_ns = started_ns
            target = targets.poll(0)
            if target is not None:
                latest_target = target
                latest_target_received_ns = time.monotonic_ns()
            target_poll_ms = (time.monotonic_ns() - started_ns) / 1e6
            commands_started_ns = time.monotonic_ns()
            for request in commands.take_all():
                command = request.command
                if command.age_ms() > args.command_max_age_ms:
                    commands.reply(
                        request,
                        backend="forcevla_mujoco",
                        accepted=False,
                        applied=False,
                        message="stale command rejected",
                    )
                    continue
                try:
                    accepted, applied, message = apply_command(command.command, command.arguments)
                    commands.reply(
                        request,
                        backend="forcevla_mujoco",
                        accepted=accepted,
                        applied=applied,
                        message=message,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    commands.reply(
                        request,
                        backend="forcevla_mujoco",
                        accepted=True,
                        applied=False,
                        message=str(exc),
                    )
            command_ms = (time.monotonic_ns() - commands_started_ns) / 1e6
            assert camera_renderer is not None
            camera_submit_started_ns = time.monotonic_ns()
            camera_requests_dropped += camera_renderer.submit_latest(frame_index)
            camera_submit_ms = (time.monotonic_ns() - camera_submit_started_ns) / 1e6
            eef_position = np.asarray(observation["robot0_eef_pos"], dtype=np.float64)
            eef_rotation = current_eef_rotation(env)
            gripper_joint_position = np.asarray(observation["robot0_gripper_qpos"], dtype=np.float64)
            gripper_joint_velocity = np.asarray(observation["robot0_gripper_qvel"], dtype=np.float64)
            mapping = mapper.action(
                latest_target,
                target_received_monotonic_ns=latest_target_received_ns,
                eef_position=eef_position,
                eef_rotation=eef_rotation,
            )
            guard_event = (mapping.guard.state, mapping.guard.reason)
            if guard_event != last_guard_event:
                if mapping.guard.reason not in {"active", "stable"}:
                    print(
                        f"{datetime.now().astimezone().isoformat()} Quest guard "
                        f"{mapping.guard.reason} seq={None if latest_target is None else latest_target.seq} "
                        f"age_ms={mapping.target_age_ms} step_m={mapping.guard.position_step_m} "
                        f"rotation_rad={mapping.guard.rotation_step_rad}",
                        flush=True,
                    )
                last_guard_event = guard_event
            was_finished = episode_finished
            if was_finished:
                mapping = MappingResult(
                    action=np.asarray(
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mapper.gripper],
                        dtype=np.float64,
                    ),
                    desired_position=eef_position.copy(),
                    desired_rotation=eef_rotation.copy(),
                    target_age_ms=mapping.target_age_ms,
                    saturated=False,
                    reason="episode_finished",
                    guard=mapping.guard,
                )
            action = mapping.action
            # Timestamp the action at the actual simulation boundary. The
            # camera snapshot was copied earlier in this tick, so its recorded
            # age is meaningful instead of being clamped from a negative value
            # against the loop-start timestamp.
            action_monotonic_ns = time.monotonic_ns()
            action_unix_ns = time.time_ns()
            step_started_ns = time.monotonic_ns()
            if was_finished:
                reward, done, info = 0.0, True, {}
            else:
                observation, reward, done, info = env.step(action)
            simulation_step_ms = (time.monotonic_ns() - step_started_ns) / 1e6

            camera_wait_started_ns = time.monotonic_ns()
            rendered_camera, new_camera_errors = camera_renderer.take_latest()
            camera_errors += new_camera_errors
            camera_wait_ms = (time.monotonic_ns() - camera_wait_started_ns) / 1e6
            if rendered_camera is not None and (
                latest_camera is None or rendered_camera.snapshot_monotonic_ns > latest_camera.snapshot_monotonic_ns
            ):
                latest_camera = rendered_camera
            assert latest_camera is not None
            camera = latest_camera
            camera_reused = camera.frame_index != frame_index
            recording_pre_action_ms = 0.0
            recording_post_action_ms = 0.0
            record_control_step = recorder is not None and should_record_control_step(
                latest_target,
                mapping,
                force_hold=mapper.force_hold,
                episode_finished=was_finished,
            )
            if record_control_step:
                assert recorder is not None
                recording_started_ns = time.monotonic_ns()
                recorder.capture_pre_action(
                    camera=camera,
                    teleop_frame_index=frame_index,
                    action_monotonic_ns=action_monotonic_ns,
                    action_unix_ns=action_unix_ns,
                    target=latest_target,
                    action=action,
                    mapping=mapping,
                    eef_position=eef_position,
                    eef_rotation=eef_rotation,
                    gripper_joint_position=gripper_joint_position,
                    gripper_joint_velocity=gripper_joint_velocity,
                )
                recording_pre_action_ms = (time.monotonic_ns() - recording_started_ns) / 1e6
            if not was_finished:
                if record_control_step:
                    assert recorder is not None
                    recording_started_ns = time.monotonic_ns()
                    recorder.capture_post_action(
                        env=env,
                        action=action,
                        reward=reward,
                        done=done,
                    )
                    recording_post_action_ms = (time.monotonic_ns() - recording_started_ns) / 1e6
                if done:
                    episode_finished = True
                    episode_finish_reason = "episode_timeout" if args.episode_max_steps > 0 else "environment_done"
                    finalize_recording(
                        disposition="saved",
                        reason=episode_finish_reason,
                        training_eligible=episode_finish_reason == "environment_done",
                    )
                    mapper.reset()
                    print(
                        "Episode finished; holding until Previous, Reset, or Next.",
                        flush=True,
                    )

            diagnostics_started_ns = time.monotonic_ns()
            wrench_samples_world = env.last_step_wrench_samples_world()
            if wrench_samples_world.shape[0] == 0:
                raise RuntimeError("environment did not expose wrist wrench telemetry")
            wrench_diagnostics = display_wrench.update(wrench_samples_world)
            wrench_diagnostics.update(insertion_wrench_diagnostics(env, wrench_diagnostics))
            pad_diagnostics = soft_pad_diagnostics(env)
            start_error = recording_start_error(
                latest_target,
                guard_ready=mapping.guard.ready,
                max_target_age_ms=args.max_target_age_ms,
                received_ns=latest_target_received_ns,
            )
            status = (
                "episode_finished"
                if episode_finished
                else "ready"
                if recorder is None
                else "running"
                if mapping.reason == "active"
                else "holding"
            )
            diagnostics_ms = (time.monotonic_ns() - diagnostics_started_ns) / 1e6
            feedback_started_ns = time.monotonic_ns()
            feedback.publish(
                TeleopFeedback(
                    backend="forcevla_mujoco",
                    episode_id=f"connector-{episode_index}",
                    frame_index=frame_index,
                    status=status,
                    target_seq=None if latest_target is None else latest_target.seq,
                    target_age_ms=mapping.target_age_ms,
                    gate_open=bool(
                        latest_target
                        and latest_target.gate_open
                        and not mapper.force_hold
                        and mapping.guard.ready
                        and not episode_finished
                    ),
                    recording=recorder is not None,
                    eef_position=eef_position.tolist(),
                    gripper=float(action[-1]),
                    action=action.tolist(),
                    eef_orientation_xyzw=matrix_to_quat_xyzw(eef_rotation),
                    desired_eef_position=mapping.desired_position.tolist(),
                    desired_eef_orientation_xyzw=matrix_to_quat_xyzw(mapping.desired_rotation),
                    diagnostics={
                        "mapping_reason": mapping.reason,
                        "saturated": mapping.saturated,
                        **mapping.guard.diagnostics(),
                        "feedback_dropped": feedback.dropped,
                        "loop_ms": (time.monotonic_ns() - started_ns) / 1e6,
                        "loop_period_ms": loop_period_ms,
                        "loop_hz": None if loop_period_ms is None else 1e3 / loop_period_ms,
                        "simulation_step_ms": simulation_step_ms,
                        "recording_pre_action_ms": recording_pre_action_ms,
                        "recording_post_action_ms": recording_post_action_ms,
                        "camera_age_ms": (time.monotonic_ns() - camera.snapshot_monotonic_ns) / 1e6,
                        "camera_snapshot_copy_ms": camera.snapshot_copy_ms,
                        "camera_queue_wait_ms": camera.queue_wait_ms,
                        "camera_render_ms": camera.render_ms,
                        "camera_jpeg_ms": camera.jpeg_ms,
                        "camera_feedback_wait_ms": camera_wait_ms,
                        "camera_source_frame_index": camera.frame_index,
                        "camera_reused": camera_reused,
                        "camera_requests_dropped": camera_requests_dropped,
                        "camera_errors": camera_errors,
                        "active_contacts": len(env.relevant_contacts()),
                        **wrench_diagnostics,
                        **pad_diagnostics,
                        "insertion_metrics": env.insertion_metrics().to_dict(),
                        "done": bool(done),
                        "episode_finished": episode_finished,
                        "recorded_steps": 0 if recorder is None else recorder.frame_count,
                        "recording_start_ready": recorder is None and not episode_finished and start_error is None,
                        "recording_start_error": start_error,
                        "session_recovery_id": args.recovery_id,
                        "session_recovery_supported": True,
                        "session_recovery_preparing": recovery_preparing,
                        "recording_state": "ready"
                        if recorder is None
                        else "recording"
                        if mapping.reason == "active"
                        else "paused",
                        "scene_seed": args.scene_seed + episode_index,
                        "collection_workflow": "manual_start_save_next_discard_reset/v3",
                        "episode_finish_reason": episode_finish_reason,
                        "info_keys": sorted(info),
                    },
                ),
                camera.agent_view_jpeg,
                camera.wrist_jpeg,
            )
            ended_ns = time.monotonic_ns()
            loop_work_ms = (ended_ns - started_ns) / 1e6
            # Keep evidence even when the guard pauses recording. Step files
            # contain active actions only, so they cannot explain these stalls.
            if max(loop_work_ms, loop_period_ms or 0) > 100 and ended_ns - last_slow_loop_log_ns >= 1_000_000_000:
                slow_loop = {
                    "frame": frame_index,
                    "recording": recorder is not None,
                    "guard_reason": mapping.guard.reason,
                    "target_age_ms": mapping.target_age_ms,
                    "period_ms": loop_period_ms,
                    "work_ms": loop_work_ms,
                    "between_loops_ms": None
                    if loop_period_ms is None or previous_loop_work_ms is None
                    else max(0.0, loop_period_ms - previous_loop_work_ms),
                    "target_poll_ms": target_poll_ms,
                    "command_ms": command_ms,
                    "camera_submit_ms": camera_submit_ms,
                    "simulation_ms": simulation_step_ms,
                    "camera_receive_ms": camera_wait_ms,
                    "record_prepare_ms": recording_pre_action_ms,
                    "record_enqueue_ms": recording_post_action_ms,
                    "writer_queue_depth": 0 if recorder is None else recorder.pending_writes,
                    "diagnostics_ms": diagnostics_ms,
                    "feedback_publish_ms": (ended_ns - feedback_started_ns) / 1e6,
                    "camera_render_ms": camera.render_ms,
                }
                print(
                    f"{datetime.now().astimezone().isoformat()} Control loop slow "
                    + json.dumps(slow_loop, separators=(",", ":")),
                    flush=True,
                )
                last_slow_loop_log_ns = ended_ns
            previous_loop_work_ms = loop_work_ms
            frame_index += 1
    finally:
        finalize_recording(
            disposition="saved" if not stop else "interrupted",
            reason="max_steps" if not stop else "process_interrupted",
            # A diagnostic process limit is not an operator acceptance signal.
            training_eligible=False,
        )
        if camera_renderer is not None:
            camera_renderer.close()
        commands.close()
        feedback.close()
        targets.close()
        context.term()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
