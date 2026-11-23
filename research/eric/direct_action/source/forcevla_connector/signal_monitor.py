"""Live MuJoCo signal collection for interactive manipulation experiments.

The Panda model used by robosuite has 6-D end-effector force / torque sensors
and torque actuators.  MuJoCo does *not* simulate an electrical motor-current
state for those actuators, so this module optionally exposes a clearly-labelled
current proxy: ``actuator_torque / motor_torque_constant``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import csv
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def _safe_name(name: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in name).strip("_")


@dataclass(frozen=True)
class SignalLayout:
    actuator_ids: np.ndarray
    actuator_names: tuple[str, ...]
    joint_dof_addresses: np.ndarray
    joint_names: tuple[str, ...]
    arm_actuator_indices: np.ndarray


def build_signal_layout(env, robot_prefix: str = "robot0") -> SignalLayout:
    """Find named actuator and joint signals without hard-coding model indexes."""
    model = env.sim.model
    actuator_ids = np.arange(model.nu, dtype=np.int32)
    actuator_names = tuple(model.actuator_id2name(index) or f"actuator_{index}" for index in actuator_ids)

    joint_names: list[str] = []
    joint_dofs: list[int] = []
    for joint_id in range(model.njnt):
        name = model.joint_id2name(joint_id)
        if name and name.startswith(f"{robot_prefix}_joint"):
            joint_names.append(name)
            joint_dofs.append(int(model.jnt_dofadr[joint_id]))

    arm_actuator_indices = np.asarray(
        [index for index, name in enumerate(actuator_names) if name.startswith(f"{robot_prefix}_torq_")],
        dtype=np.int32,
    )
    return SignalLayout(
        actuator_ids=actuator_ids,
        actuator_names=actuator_names,
        joint_dof_addresses=np.asarray(joint_dofs, dtype=np.int32),
        joint_names=tuple(joint_names),
        arm_actuator_indices=arm_actuator_indices,
    )


class SignalLogger:
    """Streams every control step to CSV and writes the same numeric data to NPZ."""

    def __init__(self, directory: str | Path, task: str, layout: SignalLayout):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).astimezone().strftime("%Y%m%d_%H%M%S")
        self.csv_path = directory / f"{task}_signals_{stamp}.csv"
        self.npz_path = self.csv_path.with_suffix(".npz")
        self.layout = layout
        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._rows: list[dict[str, float | int]] = []
        self._fieldnames = self._make_fieldnames()
        self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
        self._writer.writeheader()

    def _make_fieldnames(self) -> list[str]:
        fields = ["episode", "step", "sim_time", "contact"]
        fields += ["force_x_N", "force_y_N", "force_z_N", "torque_x_Nm", "torque_y_Nm", "torque_z_Nm"]
        fields += [f"ctrl_{_safe_name(name)}" for name in self.layout.actuator_names]
        fields += [f"actuator_force_{_safe_name(name)}" for name in self.layout.actuator_names]
        fields += [f"joint_torque_{_safe_name(name)}_Nm" for name in self.layout.joint_names]
        fields += [
            f"current_proxy_{_safe_name(self.layout.actuator_names[index])}_A"
            for index in self.layout.arm_actuator_indices
        ]
        return fields

    def log(self, values: dict[str, float | int]) -> None:
        row = {name: values.get(name, np.nan) for name in self._fieldnames}
        self._writer.writerow(row)
        self._file.flush()
        self._rows.append(row)

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        arrays = {name: np.asarray([row[name] for row in self._rows], dtype=np.float32) for name in self._fieldnames}
        np.savez_compressed(self.npz_path, **arrays)


class LiveSignalMonitor:
    """Shows F/T plus actuation signals and optionally records raw samples."""

    FORCE_COLORS = ((45, 45, 220), (40, 170, 40), (220, 90, 30))
    TORQUE_COLORS = ((190, 40, 190), (20, 170, 190), (170, 90, 20))
    JOINT_COLORS = (
        (220, 80, 40),
        (40, 150, 220),
        (70, 180, 80),
        (180, 80, 180),
        (50, 180, 190),
        (180, 150, 30),
        (100, 100, 100),
    )

    def __init__(
        self,
        env,
        get_wrench: Callable[[object], np.ndarray],
        *,
        task: str,
        log_dir: str | Path | None = None,
        motor_torque_constant: float | None = 0.1,
        history_len: int = 240,
    ):
        self.env = env
        self.get_wrench = get_wrench
        self.layout = build_signal_layout(env)
        if motor_torque_constant is not None and motor_torque_constant == 0:
            raise ValueError("motor_torque_constant must be non-zero, or use None to disable the current proxy")
        self.motor_torque_constant = motor_torque_constant
        self.wrench_baseline = np.asarray(get_wrench(env), dtype=np.float32).copy()
        self.wrench_history: deque[np.ndarray] = deque(maxlen=history_len)
        self.joint_torque_history: deque[np.ndarray] = deque(maxlen=history_len)
        self.step = 0
        self.episode = 0
        self.window_name = "ForceVLA - Live signals"
        self.logger = SignalLogger(log_dir, task, self.layout) if log_dir else None

    @property
    def log_paths(self) -> tuple[Path, Path] | None:
        if self.logger is None:
            return None
        return self.logger.csv_path, self.logger.npz_path

    def new_episode(self) -> None:
        self.episode += 1
        self.wrench_baseline = np.asarray(self.get_wrench(self.env), dtype=np.float32).copy()
        self.wrench_history.clear()
        self.joint_torque_history.clear()

    def zero_wrench(self, wrench: np.ndarray) -> None:
        self.wrench_baseline = np.asarray(wrench, dtype=np.float32).copy()
        self.wrench_history.clear()

    def sample(self, *, contact: bool) -> dict[str, np.ndarray | float | int | bool]:
        data = self.env.sim.data
        wrench = np.asarray(self.get_wrench(self.env), dtype=np.float32)
        ctrl = np.asarray(data.ctrl, dtype=np.float32).copy()
        actuator_force = np.asarray(data.actuator_force, dtype=np.float32).copy()
        joint_torque = np.asarray(data.qfrc_actuator[self.layout.joint_dof_addresses], dtype=np.float32).copy()
        if self.motor_torque_constant is None:
            current_proxy = np.empty(0, dtype=np.float32)
        else:
            current_proxy = actuator_force[self.layout.arm_actuator_indices] / self.motor_torque_constant

        self.wrench_history.append(wrench - self.wrench_baseline)
        self.joint_torque_history.append(joint_torque)
        values: dict[str, np.ndarray | float | int | bool] = {
            "wrench": wrench,
            "ctrl": ctrl,
            "actuator_force": actuator_force,
            "joint_torque": joint_torque,
            "current_proxy": current_proxy,
            "sim_time": float(data.time),
            "contact": contact,
        }
        if self.logger is not None:
            self._log(values)
        self.step += 1
        return values

    def _log(self, values: dict[str, np.ndarray | float | int | bool]) -> None:
        wrench = np.asarray(values["wrench"])
        ctrl = np.asarray(values["ctrl"])
        actuator_force = np.asarray(values["actuator_force"])
        joint_torque = np.asarray(values["joint_torque"])
        current_proxy = np.asarray(values["current_proxy"])
        row: dict[str, float | int] = {
            "episode": self.episode,
            "step": self.step,
            "sim_time": float(values["sim_time"]),
            "contact": int(bool(values["contact"])),
        }
        row.update(
            dict(
                zip(
                    ("force_x_N", "force_y_N", "force_z_N", "torque_x_Nm", "torque_y_Nm", "torque_z_Nm"),
                    wrench,
                    strict=True,
                )
            )
        )
        row.update(
            {
                f"ctrl_{_safe_name(name)}": float(value)
                for name, value in zip(self.layout.actuator_names, ctrl, strict=True)
            }
        )
        row.update(
            {
                f"actuator_force_{_safe_name(name)}": float(value)
                for name, value in zip(self.layout.actuator_names, actuator_force, strict=True)
            }
        )
        row.update(
            {
                f"joint_torque_{_safe_name(name)}_Nm": float(value)
                for name, value in zip(self.layout.joint_names, joint_torque, strict=True)
            }
        )
        if len(current_proxy):
            row.update(
                {
                    f"current_proxy_{_safe_name(self.layout.actuator_names[index])}_A": float(value)
                    for index, value in zip(self.layout.arm_actuator_indices, current_proxy, strict=True)
                }
            )
        self.logger.log(row)

    def show(self, values: dict[str, np.ndarray | float | int | bool]) -> np.ndarray:
        frame = self.draw_frame(values)
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)
        return frame

    def draw_frame(self, values: dict[str, np.ndarray | float | int | bool]) -> np.ndarray:
        width, height = 1120, 930
        canvas = np.full((height, width, 3), 247, dtype=np.uint8)
        wrench = np.asarray(values["wrench"])
        joint_torque = np.asarray(values["joint_torque"])
        actuator_force = np.asarray(values["actuator_force"])[self.layout.arm_actuator_indices]
        current_proxy = np.asarray(values["current_proxy"])
        contact = bool(values["contact"])
        status_color = (40, 40, 210) if contact else (50, 145, 50)
        cv2.putText(canvas, "LIVE MANIPULATION SIGNALS", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (25, 25, 25), 2)
        cv2.putText(
            canvas, "CONTACT" if contact else "NO CONTACT", (930, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2
        )
        cv2.putText(
            canvas,
            f"F [N]  {wrench[0]:+7.2f}  {wrench[1]:+7.2f}  {wrench[2]:+7.2f}",
            (24, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (35, 35, 35),
            1,
        )
        cv2.putText(
            canvas,
            f"T [Nm] {wrench[3]:+7.2f}  {wrench[4]:+7.2f}  {wrench[5]:+7.2f}",
            (430, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (35, 35, 35),
            1,
        )

        wrench_data = np.asarray(self.wrench_history, dtype=np.float32)
        torque_data = np.asarray(self.joint_torque_history, dtype=np.float32)
        if wrench_data.size == 0:
            wrench_data = np.zeros((1, 6), dtype=np.float32)
        if torque_data.size == 0:
            torque_data = np.zeros((1, len(joint_torque)), dtype=np.float32)
        self._draw_panel(
            canvas,
            wrench_data[:, :3],
            top=88,
            bottom=285,
            title="Delta wrist force from zero [N]",
            labels=("Fx", "Fy", "Fz"),
            colors=self.FORCE_COLORS,
            min_scale=5.0,
        )
        self._draw_panel(
            canvas,
            wrench_data[:, 3:],
            top=315,
            bottom=512,
            title="Delta wrist torque from zero [Nm]",
            labels=("Tx", "Ty", "Tz"),
            colors=self.TORQUE_COLORS,
            min_scale=0.5,
        )
        labels = tuple(
            name.rsplit("joint", 1)[-1] if "joint" in name else name[-4:] for name in self.layout.joint_names
        )
        self._draw_panel(
            canvas,
            torque_data,
            top=542,
            bottom=760,
            title="Joint drive torque qfrc_actuator [Nm]",
            labels=labels,
            colors=self.JOINT_COLORS,
            min_scale=5.0,
        )

        self._draw_vector(canvas, "Actuator torque [Nm]", actuator_force, 790, (35, 35, 35))
        if self.motor_torque_constant is None:
            self._draw_vector(canvas, "Current: unavailable (no electrical model)", np.empty(0), 830, (70, 70, 150))
        else:
            self._draw_vector(
                canvas, f"Current proxy [A], Kt={self.motor_torque_constant:g} Nm/A", current_proxy, 830, (70, 70, 150)
            )
        self._draw_vector(
            canvas,
            "Control command [Nm]",
            np.asarray(values["ctrl"])[self.layout.arm_actuator_indices],
            870,
            (35, 35, 35),
        )
        return canvas

    @staticmethod
    def _draw_vector(canvas: np.ndarray, title: str, vector: np.ndarray, y: int, color: tuple[int, int, int]) -> None:
        content = "  ".join(f"J{i + 1}:{value:+6.2f}" for i, value in enumerate(vector)) if len(vector) else "n/a"
        cv2.putText(canvas, f"{title}  {content}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    @staticmethod
    def _draw_panel(canvas, data, *, top, bottom, title, labels, colors, min_scale):
        left, right = 62, canvas.shape[1] - 24
        cv2.rectangle(canvas, (left, top), (right, bottom), (225, 225, 225), 1)
        center = (top + bottom) // 2
        cv2.line(canvas, (left, center), (right, center), (190, 190, 190), 1)
        cv2.putText(canvas, title, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 35, 35), 1)
        scale = max(min_scale, float(np.max(np.abs(data))) * 1.15)
        cv2.putText(canvas, f"+{scale:.1f}", (8, top + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
        cv2.putText(canvas, f"-{scale:.1f}", (8, bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
        xs = np.linspace(left, right, len(data)).astype(np.int32)
        half_height = max(1, (bottom - top) // 2 - 5)
        for axis, label in enumerate(labels):
            color = colors[axis % len(colors)]
            ys = (center - data[:, axis] / scale * half_height).astype(np.int32)
            points = np.column_stack([xs, ys]).reshape(-1, 1, 2)
            if len(points) > 1:
                cv2.polylines(canvas, [points], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
            legend_x = right - 80 * len(labels) + axis * 78
            cv2.line(canvas, (legend_x, top + 15), (legend_x + 18, top + 15), color, 2)
            cv2.putText(canvas, label, (legend_x + 22, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1)

    def close(self) -> None:
        if self.logger is not None:
            self.logger.close()


class TeleopVideoRecorder:
    """Record the agent camera and signal dashboard into one MP4."""

    CAMERA_WIDTH = 800
    DASHBOARD_WIDTH = 1120
    HEIGHT = 930

    def __init__(self, path: str | Path, *, fps: int, camera_name: str = "agentview"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.camera_name = camera_name
        self.frame_size = (self.CAMERA_WIDTH + self.DASHBOARD_WIDTH, self.HEIGHT)
        self._writer = cv2.VideoWriter(
            str(self.path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            self.frame_size,
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {self.path}")
        self.frame_count = 0

    def write(self, env, dashboard_bgr: np.ndarray, *, task: str, contact: bool) -> np.ndarray:
        camera_rgb = env.sim.render(width=640, height=480, camera_name=self.camera_name)
        camera_bgr = cv2.cvtColor(np.flipud(camera_rgb), cv2.COLOR_RGB2BGR)
        camera_bgr = cv2.resize(camera_bgr, (self.CAMERA_WIDTH, 600), interpolation=cv2.INTER_AREA)

        frame = np.full((self.HEIGHT, self.frame_size[0], 3), 20, dtype=np.uint8)
        frame[:, self.CAMERA_WIDTH :] = dashboard_bgr
        camera_y = (self.HEIGHT - camera_bgr.shape[0]) // 2
        frame[camera_y : camera_y + camera_bgr.shape[0], : self.CAMERA_WIDTH] = camera_bgr
        cv2.putText(frame, f"TASK: {task}", (24, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2)
        cv2.putText(
            frame,
            "CONTACT" if contact else "FREE SPACE",
            (24, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (60, 80, 240) if contact else (80, 210, 100),
            2,
        )
        self._writer.write(frame)
        self.frame_count += 1
        return frame

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
