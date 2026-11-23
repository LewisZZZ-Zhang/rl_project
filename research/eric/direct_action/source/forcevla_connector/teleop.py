"""Keyboard teleoperation for the single connector-insertion environment.

Run from the repository root:

    ./scripts/run_mujoco_keyboard_teleop.sh

Every control action can be recorded as lossless 500 Hz physics telemetry in
one HDF5 file. Console zeroing only changes the displayed wrench; raw samples
on disk are never biased or filtered.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime
import os
from pathlib import Path
import select
import sys
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "glfw")

import cv2
import numpy as np
from pynput.keyboard import Key
from robosuite.controllers.composite.composite_controller import WholeBody
from robosuite.devices import Keyboard

from forcevla_connector.environment import make_connector_env
from forcevla_connector.signal_monitor import LiveSignalMonitor
from forcevla_connector.signal_monitor import TeleopVideoRecorder
from forcevla_connector.telemetry import Hdf5TelemetryWriter


class QuitableKeyboard(Keyboard):
    """Robosuite keyboard device with Escape-to-quit and Z-to-zero."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.exit_requested = False
        self.zero_ft_requested = False
        super().__init__(*args, **kwargs)

    def on_release(self, key: Any) -> bool | None:
        if key == Key.esc:
            self.exit_requested = True
            return False
        if getattr(key, "char", None) == "z":
            self.zero_ft_requested = True
            return None
        return super().on_release(key)


def _make_env(fps: int, *, record_video: bool = False) -> Any:
    return make_connector_env(
        has_renderer=not record_video,
        has_offscreen_renderer=record_video,
        use_camera_obs=False,
        control_freq=fps,
        horizon=100_000,
        initialization_noise=None,
    )


def _device_action_to_env_action(
    env: Any,
    device: QuitableKeyboard,
    previous_gripper_actions: list[dict[str, np.ndarray]],
) -> np.ndarray | None:
    input_action = device.input2action(goal_update_mode="achieved")
    if input_action is None:
        return None

    robot = env.robots[device.active_robot]
    action_dict = deepcopy(input_action)
    for arm in robot.arms:
        if isinstance(robot.composite_controller, WholeBody):
            input_type = robot.composite_controller.joint_action_policy.input_type
        else:
            input_type = robot.part_controllers[arm].input_type
        action_dict[arm] = input_action[f"{arm}_{input_type}"]

    env_actions = [
        current_robot.create_action_vector(previous_gripper_actions[index])
        for index, current_robot in enumerate(env.robots)
    ]
    env_actions[device.active_robot] = robot.create_action_vector(action_dict)
    for gripper_key in previous_gripper_actions[device.active_robot]:
        previous_gripper_actions[device.active_robot][gripper_key] = action_dict[gripper_key]
    return np.concatenate(env_actions)


def _make_gripper_state(env: Any) -> list[dict[str, np.ndarray]]:
    return [
        {f"{arm}_gripper": np.zeros(robot.gripper[arm].dof) for arm in robot.arms if robot.gripper[arm].dof > 0}
        for robot in env.robots
    ]


STDIN_MOVE_COMMANDS = {
    "x+": (0, 1.0),
    "x-": (0, -1.0),
    "y+": (1, 1.0),
    "y-": (1, -1.0),
    "z+": (2, 1.0),
    "z-": (2, -1.0),
}


def _poll_stdin_commands(command_queue: deque[str]) -> None:
    """Accept line commands from a PTY without blocking the simulation."""
    while select.select([sys.stdin], [], [], 0.0)[0]:
        line = sys.stdin.readline()
        if not line:
            return
        parts = line.strip().lower().split()
        if not parts:
            continue
        command = parts[0]
        try:
            count = int(parts[1]) if len(parts) > 1 else 1
        except ValueError:
            print(f"Ignoring non-integer command count: {parts[1]!r}")
            continue
        if not 1 <= count <= 10_000:
            print(f"Ignoring invalid command count: {count}")
            continue
        if command not in {*STDIN_MOVE_COMMANDS, "hold", "zero", "grip", "reset", "quit"}:
            print(f"Unknown stdin command: {command}")
            continue
        command_queue.extend([command] * count)
        print(f"Queued stdin command: {command} x {count}")


def _apply_stdin_command(device: QuitableKeyboard, command: str) -> None:
    if command in STDIN_MOVE_COMMANDS:
        axis, direction = STDIN_MOVE_COMMANDS[command]
        device.pos[axis] += direction * device._pos_step * device.pos_sensitivity  # noqa: SLF001
    elif command == "zero":
        device.zero_ft_requested = True
    elif command == "grip":
        robot_index = device.active_robot
        arm_index = device.active_arm_index
        device.grasp_states[robot_index][arm_index] = not device.grasp_states[robot_index][arm_index]
    elif command == "reset":
        device._reset_state = 1  # noqa: SLF001
    elif command == "quit":
        device.exit_requested = True
    # "hold" intentionally leaves the achieved target unchanged for one step.


def _default_telemetry_path() -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return Path("forcevla_connector/recordings") / f"connector-teleop-{timestamp}.h5"


def _begin_episode(writer: Hdf5TelemetryWriter | None, episode_index: int, reason: str) -> None:
    if writer is not None:
        writer.begin_episode({"teleop_episode": episode_index, "reset_reason": reason})


def main(
    pos_sensitivity: float = 0.35,
    rot_sensitivity: float = 0.5,
    fps: int = 20,
    *,
    telemetry_out: str | Path | None = None,
    record_telemetry: bool = True,
    signals: bool = True,
    log_dir: str | Path | None = "forcevla_connector/signal_logs",
    motor_torque_constant: float | None = 0.1,
    video_out: str | Path | None = None,
    video_camera: str = "insertion_front",
    stdin_commands: bool = False,
) -> Path | None:
    """Run connector teleop and return the completed recording path, if any."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if video_out is not None and not signals:
        raise ValueError("video recording requires the live signal monitor")
    env = _make_env(fps, record_video=video_out is not None)
    writer: Hdf5TelemetryWriter | None = None
    signal_monitor: LiveSignalMonitor | None = None
    video_recorder: TeleopVideoRecorder | None = None
    recording_path: Path | None = None
    completed = False
    try:
        observation = env.reset()
        if video_out is None:
            env.render()
        if record_telemetry:
            requested_path = Path(telemetry_out) if telemetry_out is not None else _default_telemetry_path()
            writer = Hdf5TelemetryWriter(
                requested_path,
                env.telemetry_layout(),
                metadata={"source": "keyboard_teleop", "control_frequency_hz": fps},
            )
            recording_path = writer.final_path
            _begin_episode(writer, 0, "startup")
        signal_monitor = (
            LiveSignalMonitor(
                env,
                lambda current_env: current_env.wrench_sensor_world(),
                task="connector_insertion",
                log_dir=log_dir,
                motor_torque_constant=motor_torque_constant,
            )
            if signals
            else None
        )
        video_recorder = (
            TeleopVideoRecorder(video_out, fps=fps, camera_name=video_camera) if video_out is not None else None
        )

        device = QuitableKeyboard(
            env=env,
            pos_sensitivity=pos_sensitivity,
            rot_sensitivity=rot_sensitivity,
        )
        device.start_control()
        previous_gripper_actions = _make_gripper_state(env)
        wrench_bias_world = np.zeros(6, dtype=np.float64)
        command_queue: deque[str] = deque()
        episode_index = 0
        control_step = 0

        print("ForceVLA connector-insertion keyboard teleoperation is ready.")
        print("Press Escape to quit; press Z to zero only the console wrench view.")
        if recording_path is not None:
            print(f"Recording raw 500 Hz telemetry to {recording_path}.")
        if signal_monitor is not None:
            print("Live dashboard enabled; Z resets its display baseline without changing raw HDF5 samples.")
            if signal_monitor.log_paths is not None:
                print(f"Legacy 20 Hz CSV/NPZ log: {signal_monitor.log_paths[0]}")
        if video_recorder is not None:
            print(f"Recording camera + signal dashboard video to {video_recorder.path}.")
        if stdin_commands:
            print("PTY commands: x+/x-/y+/y-/z+/z-/hold/zero/grip/reset/quit [count].")

        while not device.exit_requested:
            started = time.monotonic()
            if stdin_commands:
                _poll_stdin_commands(command_queue)
                if command_queue:
                    _apply_stdin_command(device, command_queue.popleft())
            viewer = getattr(getattr(env, "viewer", None), "viewer", None)
            if viewer is not None and not viewer.is_running():
                break

            action = _device_action_to_env_action(env, device, previous_gripper_actions)
            if action is None:
                observation = env.reset()
                if video_out is None:
                    env.render()
                device.start_control()
                previous_gripper_actions = _make_gripper_state(env)
                wrench_bias_world.fill(0.0)
                if signal_monitor is not None:
                    signal_monitor.new_episode()
                episode_index += 1
                _begin_episode(writer, episode_index, "operator_reset")
                continue

            observation, reward, done, _info = env.step(action)
            if video_out is None:
                env.render()
            batch = env.last_step_telemetry()
            if batch is None:
                raise RuntimeError("environment did not produce a telemetry batch")
            endpoint_wrench_world = batch.fields["wrist_wrench_raw_world"][-1].copy()
            active_contacts = sum(event.active for event in batch.contacts)
            contact = bool(active_contacts)
            if device.zero_ft_requested:
                wrench_bias_world = endpoint_wrench_world.copy()
                if signal_monitor is not None:
                    signal_monitor.zero_wrench(endpoint_wrench_world)
                device.zero_ft_requested = False
                print(f"Console wrench zero set to {np.round(wrench_bias_world, 4)}; raw recording unchanged.")
            displayed_wrench = endpoint_wrench_world - wrench_bias_world
            signal_values = signal_monitor.sample(contact=contact) if signal_monitor is not None else None
            if signal_monitor is not None and signal_values is not None:
                if video_recorder is not None:
                    dashboard = signal_monitor.draw_frame(signal_values)
                    video_frame = video_recorder.write(
                        env,
                        dashboard,
                        task="connector_insertion",
                        contact=contact,
                    )
                    cv2.imshow("ForceVLA - Connector teleop recording", video_frame)
                    cv2.waitKey(1)
                else:
                    signal_monitor.show(signal_values)
            if writer is not None:
                writer.append_control_step(
                    batch,
                    reward=reward,
                    done=done,
                    phase="teleop",
                    metadata={
                        "active_contact_count": active_contacts,
                        "display_wrench_bias_world": wrench_bias_world,
                    },
                )

            if control_step % fps == 0:
                print(
                    f"step={control_step:05d} eef={np.round(observation['robot0_eef_pos'], 3)} "
                    f"F={np.round(displayed_wrench[:3], 2)} T={np.round(displayed_wrench[3:], 2)} "
                    f"raw_norm={np.linalg.norm(endpoint_wrench_world):.3f} contacts={active_contacts}"
                )
            control_step += 1

            if done:
                observation = env.reset()
                if video_out is None:
                    env.render()
                device.start_control()
                previous_gripper_actions = _make_gripper_state(env)
                wrench_bias_world.fill(0.0)
                if signal_monitor is not None:
                    signal_monitor.new_episode()
                episode_index += 1
                _begin_episode(writer, episode_index, "horizon")

            remaining = 1.0 / fps - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
        completed = True
    finally:
        if video_recorder is not None:
            video_recorder.close()
        if signal_monitor is not None:
            signal_monitor.close()
        if writer is not None:
            recording_path = writer.close(complete=completed)
            state = "completed" if completed else "partial"
            print(f"Telemetry recording {state}: {recording_path}")
        if signal_monitor is not None or video_recorder is not None:
            cv2.destroyAllWindows()
        env.close()
    return recording_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-sensitivity", type=float, default=0.35)
    parser.add_argument("--rot-sensitivity", type=float, default=0.5)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--telemetry-out", help="Output .h5 path (default: timestamped file in recordings/)")
    parser.add_argument("--no-record", action="store_true", help="Run without writing HDF5 telemetry")
    parser.add_argument(
        "--no-signals", action="store_true", help="Disable the legacy live signal dashboard and CSV/NPZ log"
    )
    parser.add_argument(
        "--log-dir",
        default="forcevla_connector/signal_logs",
        help="Legacy 20 Hz CSV/NPZ directory; pass an empty value to disable those files",
    )
    parser.add_argument(
        "--motor-torque-constant",
        type=float,
        default=0.1,
        help="Kt [Nm/A] for the explicitly-labelled current proxy",
    )
    parser.add_argument("--no-current-proxy", action="store_true", help="Disable the derived electrical-current proxy")
    parser.add_argument("--video-out", help="Write a combined insertion-camera + signal-dashboard MP4")
    parser.add_argument("--video-camera", default="insertion_front", help="MuJoCo camera used for recorded video")
    parser.add_argument(
        "--stdin-commands",
        action="store_true",
        help="Accept PTY commands such as 'x+ 20' and 'quit'",
    )
    arguments = parser.parse_args()
    main(
        arguments.pos_sensitivity,
        arguments.rot_sensitivity,
        arguments.fps,
        telemetry_out=arguments.telemetry_out,
        record_telemetry=not arguments.no_record,
        signals=not arguments.no_signals,
        log_dir=arguments.log_dir or None,
        motor_torque_constant=None if arguments.no_current_proxy else arguments.motor_torque_constant,
        video_out=arguments.video_out,
        video_camera=arguments.video_camera,
        stdin_commands=arguments.stdin_commands,
    )
