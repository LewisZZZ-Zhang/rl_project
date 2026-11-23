"""Scripted position and guarded-admittance baselines for connector insertion.

This module is deliberately checkpoint-independent: it establishes whether the
scene, action semantics, sensing, safety guards, and success metric are sound
before a VLA is connected to the same interface.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
import csv
from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from forcevla_connector.environment import OSC_ROTATION_OUTPUT_LIMIT
from forcevla_connector.environment import OSC_TRANSLATION_OUTPUT_LIMIT
from forcevla_connector.environment import ConnectorInsertionEnv
from forcevla_connector.environment import make_connector_env
from forcevla_connector.environment import set_connector_osc_gains
from forcevla_connector.protocol import CONTRACT_ID
from forcevla_connector.protocol import DISPLAY_NAME
from forcevla_connector.protocol import EVALUATION_SCALES
from forcevla_connector.protocol import SCHEMA_REVISION
from forcevla_connector.protocol import resolve_evaluation_split
from forcevla_connector.protocol import split_episode_seed
from forcevla_connector.spec import DEFAULT_CONNECTOR_SPEC
from forcevla_connector.spec import FixturePose
from forcevla_connector.spec import desired_plug_rotation
from forcevla_connector.spec import sample_fixture_pose

FREE_SPACE_KP = (75.0, 75.0, 75.0, 100.0, 100.0, 100.0)
FREE_SPACE_DAMPING = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
CONTACT_KP = (60.0, 60.0, 60.0, 45.0, 45.0, 45.0)
CONTACT_DAMPING = (1.0, 1.0, 1.8, 1.2, 1.2, 1.2)
TRANSLATION_OUTPUT_LIMIT = OSC_TRANSLATION_OUTPUT_LIMIT
ROTATION_OUTPUT_LIMIT = OSC_ROTATION_OUTPUT_LIMIT

StepObserver = Callable[[ConnectorInsertionEnv, np.ndarray, float, bool, str], None]


@dataclass(frozen=True)
class ControllerSettings:
    approach_height: float = 0.020
    preinsert_height: float = 0.010
    # The position baseline always stops here. The guarded controller may
    # probe farther because the hidden pad surface changes every episode.
    final_depth: float = 0.045
    guarded_max_depth: float = 0.052
    axial_speed: float = 0.002
    max_free_translation_step: float = 0.008
    max_insert_translation_step: float = 0.008
    max_rotation_step_deg: float = 1.5
    position_tolerance: float = 0.0018
    angle_tolerance_deg: float = 1.2
    settle_steps: int = 24
    transition_dwell: int = 3
    approach_timeout: int = 360
    preinsert_timeout: int = 100
    insert_timeout: int = 1050
    admittance_gain: float = 0.00120
    admittance_limit: float = 0.006
    lateral_admittance_deadband_n: float = 0.5
    rotational_admittance_gain: float = 0.35
    rotational_admittance_limit_deg: float = 2.5
    rotational_admittance_deadband_nm: float = 0.01
    force_filter_alpha: float = 0.50
    target_axial_force: float = 4.5
    target_axial_force_deadband: float = 0.45
    axial_force_admittance_gain: float = 0.0005
    max_axial_retract_speed: float = 0.001
    policy_terminal_dwell_steps: int = DEFAULT_CONNECTOR_SPEC.success_dwell_steps
    force_guard_norm: float = 20.0
    torque_guard_norm: float = 1.0


@dataclass
class TrialResult:
    controller: str
    seed: int
    success: bool
    abort_reason: str
    steps: int
    simulated_seconds: float
    fixture_x: float
    fixture_y: float
    fixture_yaw_deg: float
    estimated_x: float
    estimated_y: float
    final_depth_mm: float
    final_lateral_x_mm: float
    final_lateral_y_mm: float
    final_angle_deg: float
    soft_pad_height_mm: float
    soft_pad_rest_surface_depth_mm: float
    final_soft_pad_compression_mm: float
    final_soft_pad_maximum_compression_mm: float
    final_soft_pad_contact: bool
    force_target_reached: bool
    success_dwell_steps: int
    peak_force_n: float
    p95_force_n: float
    peak_torque_nm: float
    p95_torque_nm: float
    overload_impulse_ns: float
    max_penetration_mm: float
    contact_steps: int
    action_steps: int
    saturated_action_fraction: float
    wrench_bias_world: list[float]
    correction_x_mm: float
    correction_y_mm: float
    yaw_correction_deg: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GuardedInsertionPolicyState:
    """Controller-owned axial state with no simulator task truth."""

    commanded_depth: float
    yaw_correction: float = 0.0
    force_target_dwell: int = 0


@dataclass(frozen=True)
class RawWrenchSafetySample:
    """Safety/reporting summary for unfiltered compensated sample(s)."""

    force_norm_n: float
    torque_norm_nm: float
    overload_impulse_ns: float
    guard_reason: str | None


def evaluate_raw_wrench_safety_sample(
    *,
    raw_compensated_wrench: np.ndarray,
    dt: float,
    settings: ControllerSettings,
) -> RawWrenchSafetySample:
    """Evaluate instantaneous safety before any controller-side filtering."""
    wrench = np.asarray(raw_compensated_wrench, dtype=np.float64).reshape(6)
    force_norm = float(np.linalg.norm(wrench[:3]))
    torque_norm = float(np.linalg.norm(wrench[3:]))
    reason = None
    if force_norm > settings.force_guard_norm:
        reason = "force_guard"
    elif torque_norm > settings.torque_guard_norm:
        reason = "torque_guard"
    return RawWrenchSafetySample(
        force_norm_n=force_norm,
        torque_norm_nm=torque_norm,
        overload_impulse_ns=max(0.0, force_norm - settings.force_guard_norm) * float(dt),
        guard_reason=reason,
    )


def compensated_wrench_trace_for_control_step(
    *,
    substep_samples_world: np.ndarray,
    endpoint_sample_world: np.ndarray,
    bias_world: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Select and compensate one control step's raw safety samples.

    When the 500 Hz trace is present it already contains the post-step
    endpoint, so the separately-read endpoint must not be appended again.
    The endpoint is only a compatibility fallback for an empty trace.
    """
    trace = np.asarray(substep_samples_world, dtype=np.float64)
    if trace.ndim != 2 or trace.shape[1:] != (6,):
        raise ValueError(f"substep wrench trace must have shape (N, 6), got {trace.shape}")
    endpoint = np.asarray(endpoint_sample_world, dtype=np.float64).reshape(6)
    bias = np.asarray(bias_world, dtype=np.float64).reshape(6)
    selected = trace if trace.shape[0] else endpoint.reshape(1, 6)
    if not np.isfinite(selected).all() or not np.isfinite(bias).all():
        raise ValueError("wrench trace and bias must be finite")
    return selected - bias, bool(trace.shape[0])


def summarize_raw_wrench_safety_trace(
    *,
    compensated_wrenches: np.ndarray,
    sample_dt: float,
    settings: ControllerSettings,
) -> RawWrenchSafetySample:
    """Reduce an unfiltered 500 Hz trace without hiding any spike."""
    trace = np.asarray(compensated_wrenches, dtype=np.float64)
    if trace.ndim != 2 or trace.shape[1:] != (6,) or trace.shape[0] == 0:
        raise ValueError(f"compensated wrench trace must have shape (N>0, 6), got {trace.shape}")
    force_norms = np.linalg.norm(trace[:, :3], axis=1)
    torque_norms = np.linalg.norm(trace[:, 3:], axis=1)
    reason = None
    if np.any(force_norms > settings.force_guard_norm):
        reason = "force_guard"
    elif np.any(torque_norms > settings.torque_guard_norm):
        reason = "torque_guard"
    return RawWrenchSafetySample(
        force_norm_n=float(np.max(force_norms)),
        torque_norm_nm=float(np.max(torque_norms)),
        overload_impulse_ns=float(np.sum(np.maximum(0.0, force_norms - settings.force_guard_norm)) * float(sample_dt)),
        guard_reason=reason,
    )


def update_guarded_insertion_policy(
    *,
    state: GuardedInsertionPolicyState,
    filtered_axial_force: float,
    filtered_torque_z: float,
    dt: float,
    settings: ControllerSettings,
) -> None:
    """Advance guarded axial control using policy-owned state and wrist force.

    In particular, this interface intentionally has no measured insertion
    depth, pad state, geometry metric, fixture truth, simulator contact, or
    environment input. ``commanded_depth`` is controller memory, not task
    truth. The controller advances below the force band, holds in the band,
    and unloads gently above it.
    """
    torque_z = float(filtered_torque_z)
    deadband = settings.rotational_admittance_deadband_nm
    effective_torque_z = math.copysign(max(0.0, abs(torque_z) - deadband), torque_z)
    state.yaw_correction = float(
        np.clip(
            state.yaw_correction - settings.rotational_admittance_gain * effective_torque_z * float(dt),
            -math.radians(settings.rotational_admittance_limit_deg),
            math.radians(settings.rotational_admittance_limit_deg),
        )
    )

    axial_force = abs(float(filtered_axial_force))
    force_error = axial_force - settings.target_axial_force
    deadband = settings.target_axial_force_deadband
    if force_error < -deadband:
        state.commanded_depth = min(
            settings.guarded_max_depth,
            state.commanded_depth + settings.axial_speed * float(dt),
        )
        state.force_target_dwell = 0
    elif force_error > deadband:
        retract_speed = min(
            settings.max_axial_retract_speed,
            settings.axial_force_admittance_gain * (force_error - deadband),
        )
        state.commanded_depth = max(
            -settings.preinsert_height,
            state.commanded_depth - retract_speed * float(dt),
        )
        state.force_target_dwell = 0
    else:
        state.force_target_dwell += 1


def _limit_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= limit or norm < 1e-12:
        return vector
    return vector * (limit / norm)


def absolute_pose_to_osc_delta_action(
    *,
    current_position: np.ndarray,
    current_rotation: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    max_translation_step: float = 0.002,
    max_rotation_step: float = math.radians(1.5),
    translation_output_limit: float = TRANSLATION_OUTPUT_LIMIT,
    rotation_output_limit: float = ROTATION_OUTPUT_LIMIT,
    gripper: float = 1.0,
) -> np.ndarray:
    """Map an absolute SE(3) target to robosuite OSC's normalized world delta."""
    current_position = np.asarray(current_position, dtype=np.float64).reshape(3)
    target_position = np.asarray(target_position, dtype=np.float64).reshape(3)
    current_rotation = np.asarray(current_rotation, dtype=np.float64).reshape(3, 3)
    target_rotation = np.asarray(target_rotation, dtype=np.float64).reshape(3, 3)
    translation = _limit_norm(target_position - current_position, max_translation_step)
    # OSC premultiplies the achieved orientation by this base/world-frame delta.
    rotation_vector = Rotation.from_matrix(target_rotation @ current_rotation.T).as_rotvec()
    rotation_vector = _limit_norm(rotation_vector, max_rotation_step)
    action = np.zeros(7, dtype=np.float32)
    action[:3] = translation / translation_output_limit
    action[3:6] = rotation_vector / rotation_output_limit
    action[6] = float(np.clip(gripper, -1.0, 1.0))
    return np.clip(action, -1.0, 1.0)


def _target_eef_pose(
    fixture: FixturePose,
    depth: float,
    lateral_correction: np.ndarray,
    eef_to_plug_rotation: np.ndarray,
    yaw_correction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    socket_rotation = fixture.rotation
    target_plug_rotation = desired_plug_rotation(
        socket_rotation @ Rotation.from_rotvec([0.0, 0.0, float(yaw_correction)]).as_matrix()
    )
    target_eef_rotation = target_plug_rotation @ np.asarray(eef_to_plug_rotation).T
    relative_tip = np.array(
        [float(lateral_correction[0]), float(lateral_correction[1]), -depth],
        dtype=np.float64,
    )
    target_tip = fixture.position + socket_rotation @ relative_tip
    local_tip = np.array([0.0, 0.0, DEFAULT_CONNECTOR_SPEC.tip_from_eef], dtype=np.float64)
    target_eef = target_tip - target_plug_rotation @ local_tip
    return target_eef, target_eef_rotation


def _current_eef_rotation(obs: dict[str, Any]) -> np.ndarray:
    quat_xyzw = np.asarray(obs["robot0_eef_quat_site"], dtype=np.float64).reshape(4)
    return Rotation.from_quat(quat_xyzw).as_matrix()


def _pose_reached(
    obs: dict[str, Any],
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    settings: ControllerSettings,
) -> bool:
    position_error = np.linalg.norm(target_position - np.asarray(obs["robot0_eef_pos"], dtype=np.float64))
    angle_error = np.degrees(
        np.linalg.norm(Rotation.from_matrix(target_rotation @ _current_eef_rotation(obs).T).as_rotvec())
    )
    return bool(position_error <= settings.position_tolerance and angle_error <= settings.angle_tolerance_deg)


def _step_to_pose(
    env: ConnectorInsertionEnv,
    obs: dict[str, Any],
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    settings: ControllerSettings,
    max_translation_step: float | None = None,
    step_observer: StepObserver | None = None,
    phase: str = "",
) -> tuple[dict[str, Any], np.ndarray, bool]:
    action = absolute_pose_to_osc_delta_action(
        current_position=obs["robot0_eef_pos"],
        current_rotation=_current_eef_rotation(obs),
        target_position=target_position,
        target_rotation=target_rotation,
        max_translation_step=(
            settings.max_free_translation_step if max_translation_step is None else max_translation_step
        ),
        max_rotation_step=math.radians(settings.max_rotation_step_deg),
    )
    next_obs, reward, done, _info = env.step(action)
    if step_observer is not None:
        step_observer(env, action.copy(), float(reward), bool(done), phase)
    return next_obs, action, bool(done)


def run_trial(
    *,
    controller: str,
    seed: int,
    actual_fixture: FixturePose,
    estimated_fixture: FixturePose | None = None,
    settings: ControllerSettings | None = None,
    log_every: int = 0,
    step_observer: StepObserver | None = None,
) -> TrialResult:
    if controller not in {"position", "guarded"}:
        raise ValueError(f"Unknown controller {controller!r}")
    if estimated_fixture is None:
        estimated_fixture = FixturePose()
    if settings is None:
        settings = ControllerSettings()
    # The environment horizon is only an outer fail-safe.  Phase-specific
    # controller timeouts below own the rollout duration, so a slower, safer
    # development setting must not be silently truncated by a stale constant.
    controller_horizon = (
        settings.settle_steps
        + settings.approach_timeout
        + settings.preinsert_timeout
        + settings.insert_timeout
        + settings.policy_terminal_dwell_steps
        + 1
    )
    env = make_connector_env(
        fixture_pose=actual_fixture,
        seed=seed,
        horizon=controller_horizon,
    )
    dt = 1.0 / float(env.control_freq)
    physics_dt = float(env.model_timestep)
    force_norms: list[float] = []
    torque_norms: list[float] = []
    baseline_samples: list[np.ndarray] = []
    overload_impulse = 0.0
    max_penetration = 0.0
    contact_steps = 0
    saturated_actions = 0
    all_actions = 0
    step = 0
    scoring_dwell = 0
    max_scoring_dwell = 0
    policy_terminal_dwell = 0
    forbidden_contact_seen = False
    abort_reason = "horizon"
    correction = np.zeros(2, dtype=np.float64)
    filtered_wrench = np.zeros(6, dtype=np.float64)
    policy_state = GuardedInsertionPolicyState(commanded_depth=-settings.preinsert_height)

    def record_action_and_contact(
        action: np.ndarray,
        contacts: list[tuple[str, str, float]],
    ) -> None:
        nonlocal contact_steps, saturated_actions, all_actions
        all_actions += 1
        saturated_actions += int(bool(np.any(np.abs(action[:6]) >= 0.999)))
        contact_steps += int(bool(contacts))

    def record(
        action: np.ndarray | None,
        bias_world: np.ndarray,
    ) -> tuple[np.ndarray, RawWrenchSafetySample]:
        nonlocal overload_impulse, max_penetration, filtered_wrench
        endpoint_world = env.wrench_sensor_world()
        endpoint_compensated = endpoint_world - bias_world
        alpha = settings.force_filter_alpha
        filtered_wrench = alpha * endpoint_compensated + (1.0 - alpha) * filtered_wrench
        # Filtering is controller-only.  Safety, peaks, P95, and impulse use
        # all unfiltered 500 Hz samples.  The 20 Hz endpoint is used only when
        # an environment cannot provide a substep trace.
        compensated_trace, used_substep_trace = compensated_wrench_trace_for_control_step(
            substep_samples_world=env.last_step_wrench_samples_world(),
            endpoint_sample_world=endpoint_world,
            bias_world=bias_world,
        )
        safety_sample = summarize_raw_wrench_safety_trace(
            compensated_wrenches=compensated_trace,
            sample_dt=physics_dt if used_substep_trace else dt,
            settings=settings,
        )
        force_norms.extend(np.linalg.norm(compensated_trace[:, :3], axis=1).tolist())
        torque_norms.extend(np.linalg.norm(compensated_trace[:, 3:], axis=1).tolist())
        overload_impulse += safety_sample.overload_impulse_ns
        contacts = env.relevant_contacts()
        if contacts:
            max_penetration = max(
                max_penetration,
                0.0,
                -min(contact_record[2] for contact_record in contacts),
            )
        if action is not None:
            record_action_and_contact(action, contacts)
        if safety_sample.guard_reason == "force_guard":
            reported_wrench = compensated_trace[int(np.argmax(np.linalg.norm(compensated_trace[:, :3], axis=1)))]
        elif safety_sample.guard_reason == "torque_guard":
            reported_wrench = compensated_trace[int(np.argmax(np.linalg.norm(compensated_trace[:, 3:], axis=1)))]
        else:
            reported_wrench = endpoint_compensated
        return reported_wrench, safety_sample

    try:
        obs = env.reset()
        _tip, _plug_position, plug_rotation = env.plug_pose()
        eef_to_plug_rotation = _current_eef_rotation(obs).T @ plug_rotation
        set_connector_osc_gains(env, FREE_SPACE_KP, FREE_SPACE_DAMPING)
        hold_position = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        hold_rotation = _current_eef_rotation(obs)
        for settle_index in range(settings.settle_steps):
            obs, action, done = _step_to_pose(
                env,
                obs,
                hold_position,
                hold_rotation,
                settings,
                step_observer=step_observer,
                phase="settle",
            )
            step += 1
            record_action_and_contact(action, env.relevant_contacts())
            if settle_index >= settings.settle_steps // 2:
                baseline_samples.append(env.wrench_sensor_world())
            if done:
                abort_reason = "done_during_settle"
                break
        bias_world = np.mean(baseline_samples, axis=0) if baseline_samples else env.wrench_sensor_world()
        filtered_wrench[:] = 0.0

        if abort_reason == "done_during_settle":
            pass
        else:
            approach_target, target_rotation = _target_eef_pose(
                estimated_fixture,
                -settings.approach_height,
                correction,
                eef_to_plug_rotation,
            )
            consecutive = 0
            for _ in range(settings.approach_timeout):
                obs, action, done = _step_to_pose(
                    env,
                    obs,
                    approach_target,
                    target_rotation,
                    settings,
                    step_observer=step_observer,
                    phase="approach",
                )
                step += 1
                _raw_wrench, safety_sample = record(action, bias_world)
                if safety_sample.guard_reason:
                    abort_reason = safety_sample.guard_reason
                    break
                consecutive = consecutive + 1 if _pose_reached(obs, approach_target, target_rotation, settings) else 0
                if consecutive >= settings.transition_dwell:
                    break
                if done:
                    break
            else:
                abort_reason = "approach_timeout"
            if consecutive < settings.transition_dwell and abort_reason not in {
                "approach_timeout",
                "force_guard",
                "torque_guard",
            }:
                abort_reason = "done_during_approach"

        if abort_reason not in {
            "done_during_settle",
            "approach_timeout",
            "done_during_approach",
            "force_guard",
            "torque_guard",
        }:
            preinsert_target, target_rotation = _target_eef_pose(
                estimated_fixture,
                -settings.preinsert_height,
                correction,
                eef_to_plug_rotation,
            )
            consecutive = 0
            for _ in range(settings.preinsert_timeout):
                obs, action, done = _step_to_pose(
                    env,
                    obs,
                    preinsert_target,
                    target_rotation,
                    settings,
                    step_observer=step_observer,
                    phase="preinsert",
                )
                step += 1
                _raw_wrench, safety_sample = record(action, bias_world)
                if safety_sample.guard_reason:
                    abort_reason = safety_sample.guard_reason
                    break
                consecutive = consecutive + 1 if _pose_reached(obs, preinsert_target, target_rotation, settings) else 0
                if consecutive >= settings.transition_dwell:
                    break
                if done:
                    break
            else:
                abort_reason = "preinsert_timeout"
            if consecutive < settings.transition_dwell and abort_reason not in {
                "preinsert_timeout",
                "force_guard",
                "torque_guard",
            }:
                abort_reason = "done_during_preinsert"

        if abort_reason not in {
            "done_during_settle",
            "approach_timeout",
            "done_during_approach",
            "preinsert_timeout",
            "done_during_preinsert",
            "force_guard",
            "torque_guard",
        }:
            if controller == "guarded":
                set_connector_osc_gains(env, CONTACT_KP, CONTACT_DAMPING)
            policy_state = GuardedInsertionPolicyState(commanded_depth=-settings.preinsert_height)
            abort_reason = "insert_timeout"
            for insert_index in range(settings.insert_timeout):
                socket_wrench = np.concatenate(
                    [
                        estimated_fixture.rotation.T @ filtered_wrench[:3],
                        estimated_fixture.rotation.T @ filtered_wrench[3:],
                    ]
                )
                if controller == "guarded":
                    # The wrist sensor reports the reaction transmitted into
                    # the robot; moving opposite that measured lateral load
                    # unloads the contacted socket wall.
                    lateral_force = socket_wrench[:2]
                    effective_lateral_force = np.sign(lateral_force) * np.maximum(
                        0.0,
                        np.abs(lateral_force) - settings.lateral_admittance_deadband_n,
                    )
                    correction -= settings.admittance_gain * effective_lateral_force * dt
                    correction = np.clip(correction, -settings.admittance_limit, settings.admittance_limit)
                    update_guarded_insertion_policy(
                        state=policy_state,
                        filtered_axial_force=float(socket_wrench[2]),
                        filtered_torque_z=float(socket_wrench[5]),
                        dt=dt,
                        settings=settings,
                    )
                else:
                    policy_state.commanded_depth = min(
                        settings.final_depth,
                        policy_state.commanded_depth + settings.axial_speed * dt,
                    )
                target_position, target_rotation = _target_eef_pose(
                    estimated_fixture,
                    policy_state.commanded_depth,
                    correction,
                    eef_to_plug_rotation,
                    policy_state.yaw_correction,
                )
                obs, action, done = _step_to_pose(
                    env,
                    obs,
                    target_position,
                    target_rotation,
                    settings,
                    max_translation_step=settings.max_insert_translation_step,
                    step_observer=step_observer,
                    phase="insert",
                )
                step += 1
                raw_wrench, safety_sample = record(action, bias_world)
                force_norm = safety_sample.force_norm_n
                torque_norm = safety_sample.torque_norm_nm
                metrics = env.insertion_metrics()
                forbidden_contact_seen = forbidden_contact_seen or env.has_forbidden_contact()
                scoring_safe = safety_sample.guard_reason is None and not forbidden_contact_seen
                # Privileged geometry/contact truth never alters a command or
                # recovery decision; the evaluator may terminate only after
                # the declared success dwell has been observed.
                scoring_dwell = (
                    scoring_dwell + 1 if env.task_success() and scoring_safe else 0
                )
                max_scoring_dwell = max(max_scoring_dwell, scoring_dwell)
                if controller == "guarded":
                    policy_terminal_dwell = policy_state.force_target_dwell
                else:
                    command_at_terminal_depth = policy_state.commanded_depth >= settings.final_depth - 1e-12
                    policy_terminal_dwell = policy_terminal_dwell + 1 if command_at_terminal_depth else 0
                if log_every and insert_index % log_every == 0:
                    print(
                        f"seed={seed:03d} controller={controller} insert={insert_index:03d} "
                        f"depth={metrics.depth * 1000:6.2f}mm "
                        f"lat=({metrics.lateral_x * 1000:5.2f},{metrics.lateral_y * 1000:5.2f})mm "
                        f"Fraw={force_norm:5.2f}N Traw={torque_norm:5.3f}Nm "
                        f"Fs=({socket_wrench[0]:5.2f},{socket_wrench[1]:5.2f},{socket_wrench[2]:5.2f})N "
                        f"corr=({correction[0] * 1000:5.2f},{correction[1] * 1000:5.2f})mm "
                        f"yawcorr={math.degrees(policy_state.yaw_correction):5.2f}deg "
                        f"force_dwell={policy_state.force_target_dwell} "
                        f"policy_dwell={policy_terminal_dwell} score_dwell={scoring_dwell}"
                    )
                    contacts_now = env.relevant_contacts()
                    if contacts_now:
                        print("  contacts:", contacts_now)
                        relevant_pairs = {frozenset((first, second)) for first, second, _distance in contacts_now}
                        for contact_index in range(env.sim.data.ncon):
                            contact = env.sim.data.contact[contact_index]
                            first = env.sim.model.geom_id2name(contact.geom1) or ""
                            second = env.sim.model.geom_id2name(contact.geom2) or ""
                            if frozenset((first, second)) not in relevant_pairs:
                                continue
                            contact_force = np.zeros(6, dtype=np.float64)
                            mujoco.mj_contactForce(
                                env.sim.model._model,  # noqa: SLF001 -- robosuite MuJoCo wrapper
                                env.sim.data._data,  # noqa: SLF001 -- robosuite MuJoCo wrapper
                                contact_index,
                                contact_force,
                            )
                            frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
                            print(
                                "  contact_force_world:",
                                (frame.T @ contact_force[:3]).round(3).tolist(),
                                "normal:",
                                frame[0].round(3).tolist(),
                                "local:",
                                contact_force[:3].round(3).tolist(),
                            )
                if safety_sample.guard_reason:
                    if log_every:
                        print(
                            "  raw_guard_wrench=",
                            np.asarray(raw_wrench).round(4).tolist(),
                        )
                    abort_reason = safety_sample.guard_reason
                    break
                if policy_terminal_dwell >= settings.policy_terminal_dwell_steps:
                    if forbidden_contact_seen:
                        abort_reason = "forbidden_contact"
                    elif scoring_dwell >= env.connector_spec.success_dwell_steps:
                        abort_reason = "success"
                    else:
                        abort_reason = (
                            "force_target_without_task_success"
                            if controller == "guarded"
                            else "policy_complete_without_success"
                        )
                    break
                if done:
                    abort_reason = "environment_done"
                    break

        metrics = env.insertion_metrics()
        soft_pad = env.soft_pad_state()
        success = abort_reason == "success"
        peak_force = max(force_norms, default=0.0)
        peak_torque = max(torque_norms, default=0.0)
        p95_force = float(np.percentile(force_norms, 95)) if force_norms else 0.0
        p95_torque = float(np.percentile(torque_norms, 95)) if torque_norms else 0.0
        return TrialResult(
            controller=controller,
            seed=seed,
            success=success,
            abort_reason=abort_reason,
            steps=step,
            simulated_seconds=step * dt,
            fixture_x=actual_fixture.x,
            fixture_y=actual_fixture.y,
            fixture_yaw_deg=math.degrees(actual_fixture.yaw),
            estimated_x=estimated_fixture.x,
            estimated_y=estimated_fixture.y,
            final_depth_mm=metrics.depth * 1000.0,
            final_lateral_x_mm=metrics.lateral_x * 1000.0,
            final_lateral_y_mm=metrics.lateral_y * 1000.0,
            final_angle_deg=metrics.angle_deg,
            soft_pad_height_mm=soft_pad.height * 1000.0,
            soft_pad_rest_surface_depth_mm=soft_pad.rest_surface_depth * 1000.0,
            final_soft_pad_compression_mm=soft_pad.compression * 1000.0,
            final_soft_pad_maximum_compression_mm=soft_pad.maximum_compression * 1000.0,
            final_soft_pad_contact=soft_pad.contact,
            force_target_reached=policy_state.force_target_dwell >= settings.policy_terminal_dwell_steps,
            success_dwell_steps=max_scoring_dwell,
            peak_force_n=peak_force,
            p95_force_n=p95_force,
            peak_torque_nm=peak_torque,
            p95_torque_nm=p95_torque,
            overload_impulse_ns=overload_impulse,
            max_penetration_mm=max_penetration * 1000.0,
            contact_steps=contact_steps,
            action_steps=all_actions,
            saturated_action_fraction=(saturated_actions / all_actions) if all_actions else 0.0,
            wrench_bias_world=bias_world.tolist(),
            correction_x_mm=correction[0] * 1000.0,
            correction_y_mm=correction[1] * 1000.0,
            yaw_correction_deg=math.degrees(policy_state.yaw_correction),
        )
    finally:
        env.close()


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def aggregate_results(results: Iterable[TrialResult]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[TrialResult]] = {}
    for result in results:
        grouped.setdefault(result.controller, []).append(result)
    summary: dict[str, dict[str, Any]] = {}
    for controller, trials in grouped.items():
        successes = sum(trial.success for trial in trials)
        low, high = wilson_interval(successes, len(trials))
        summary[controller] = {
            "trials": len(trials),
            "successes": successes,
            "success_rate": successes / len(trials),
            "success_rate_wilson95": [low, high],
            "median_peak_force_n": statistics.median(trial.peak_force_n for trial in trials),
            "p95_of_peak_force_n": float(np.percentile([trial.peak_force_n for trial in trials], 95)),
            "max_peak_force_n": max(trial.peak_force_n for trial in trials),
            "median_peak_torque_nm": statistics.median(trial.peak_torque_nm for trial in trials),
            "p95_of_peak_torque_nm": float(np.percentile([trial.peak_torque_nm for trial in trials], 95)),
            "max_peak_torque_nm": max(trial.peak_torque_nm for trial in trials),
            "total_overload_impulse_ns": sum(trial.overload_impulse_ns for trial in trials),
            "safety_guard_aborts": sum(trial.abort_reason in {"force_guard", "torque_guard"} for trial in trials),
            "median_completion_s": statistics.median(trial.simulated_seconds for trial in trials),
            "abort_reasons": {
                reason: sum(trial.abort_reason == reason for trial in trials)
                for reason in sorted({trial.abort_reason for trial in trials})
            },
        }
    return summary


def paired_controller_comparison(results: Iterable[TrialResult]) -> dict[str, Any] | None:
    """Compare paired position / guarded successes with an exact McNemar test."""
    indexed = {(result.controller, result.seed): result for result in results}
    position_seeds = {seed for controller, seed in indexed if controller == "position"}
    guarded_seeds = {seed for controller, seed in indexed if controller == "guarded"}
    paired_seeds = sorted(position_seeds & guarded_seeds)
    if not paired_seeds:
        return None

    guarded_only = sum(
        indexed["guarded", seed].success and not indexed["position", seed].success for seed in paired_seeds
    )
    position_only = sum(
        indexed["position", seed].success and not indexed["guarded", seed].success for seed in paired_seeds
    )
    both_success = sum(indexed["position", seed].success and indexed["guarded", seed].success for seed in paired_seeds)
    both_fail = len(paired_seeds) - guarded_only - position_only - both_success
    discordant = guarded_only + position_only
    if discordant == 0:
        exact_p = 1.0
    else:
        lower_tail = sum(math.comb(discordant, index) for index in range(min(guarded_only, position_only) + 1)) / (
            2**discordant
        )
        exact_p = min(1.0, 2.0 * lower_tail)
    return {
        "paired_trials": len(paired_seeds),
        "both_success": both_success,
        "both_fail": both_fail,
        "guarded_only_success": guarded_only,
        "position_only_success": position_only,
        "exact_mcnemar_two_sided_p": exact_p,
    }


def write_results(path: Path, results: list[TrialResult], metadata: dict[str, Any]) -> tuple[Path, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".json")
    csv_path = path.with_suffix(".csv")
    payload = {
        "metadata": metadata,
        "summary": aggregate_results(results),
        "paired_comparison": paired_controller_comparison(results),
        "trials": [result.to_dict() for result in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].to_dict()) if results else [],
            lineterminator="\n",
        )
        if results:
            writer.writeheader()
            writer.writerows(result.to_dict() for result in results)
    return json_path, csv_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-scale",
        choices=tuple(EVALUATION_SCALES),
        default=None,
        help="named public seed split (default: development)",
    )
    parser.add_argument("--trials", type=int, default=None, help="trials per controller")
    parser.add_argument(
        "--controller",
        choices=("position", "guarded", "both"),
        default="both",
    )
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--xy-range-mm", type=float, default=3.0)
    parser.add_argument("--yaw-range-deg", type=float, default=2.0)
    parser.add_argument("--oracle-fixture-pose", action="store_true")
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/connector_insertion_benchmark"),
    )
    args = parser.parse_args(argv)
    try:
        selection = resolve_evaluation_split(
            evaluation_scale_name=args.evaluation_scale,
            trials=args.trials,
            seed_start=args.seed_start,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.evaluation_split = selection.evaluation_split
    args.seed_start = selection.seed_start
    args.trials = selection.trials
    args.held_out = selection.held_out
    return args


def main() -> None:
    args = parse_args()
    controllers = ("position", "guarded") if args.controller == "both" else (args.controller,)
    results: list[TrialResult] = []
    for controller in controllers:
        for seed in range(args.seed_start, args.seed_start + args.trials):
            domain_seeds = split_episode_seed(seed)
            actual = sample_fixture_pose(
                domain_seeds.geometry,
                xy_range=args.xy_range_mm / 1000.0,
                yaw_range_deg=args.yaw_range_deg,
            )
            estimate = actual if args.oracle_fixture_pose else FixturePose()
            result = run_trial(
                controller=controller,
                seed=seed,
                actual_fixture=actual,
                estimated_fixture=estimate,
                log_every=args.log_every,
            )
            results.append(result)
            print(
                f"controller={controller:8s} seed={seed:03d} success={result.success} "
                f"reason={result.abort_reason:18s} depth={result.final_depth_mm:6.2f}mm "
                f"lateral=({result.final_lateral_x_mm:5.2f},{result.final_lateral_y_mm:5.2f})mm "
                f"peakF={result.peak_force_n:6.2f}N"
            )
    metadata = {
        "contract_id": CONTRACT_ID,
        "schema_revision": SCHEMA_REVISION,
        "display_name": DISPLAY_NAME,
        "created_utc": datetime.now(UTC).isoformat(),
        "evaluation_split": args.evaluation_split,
        "seed_start": args.seed_start,
        "trials": args.trials,
        "held_out": args.held_out,
        "connector_spec": DEFAULT_CONNECTOR_SPEC.to_dict(),
        "controller_settings": asdict(ControllerSettings()),
        "osc_gains": {
            "free_space_kp": list(FREE_SPACE_KP),
            "free_space_damping_ratio": list(FREE_SPACE_DAMPING),
            "contact_kp": list(CONTACT_KP),
            "contact_damping_ratio": list(CONTACT_DAMPING),
        },
        "control_frequency_hz": 20,
        "physics_frequency_hz": 500,
        "safety_sampling": "raw_tare_compensated_500hz_physics_substeps",
        "randomization_domains": {
            "geometry": "enabled via split_episode_seed(root).geometry",
            "dynamics": "disabled (fixed declared contact parameters)",
            "sensor": "disabled (deterministic simulated sensor plus episode tare)",
            "vision": "disabled (scripted baselines do not consume images)",
            "control": "disabled (fixed 20 Hz policy clock)",
        },
        "fixture_randomization": {
            "xy_range_mm": args.xy_range_mm,
            "yaw_range_deg": args.yaw_range_deg,
            "oracle_fixture_pose": args.oracle_fixture_pose,
            "seed_start": args.seed_start,
        },
    }
    json_path, csv_path = write_results(args.output, results, metadata)
    print(
        json.dumps(
            {
                "summary": aggregate_results(results),
                "paired_comparison": paired_controller_comparison(results),
            },
            indent=2,
            sort_keys=True,
        )
    )
    print("JSON:", json_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
