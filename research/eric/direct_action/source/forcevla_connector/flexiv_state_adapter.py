from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class FlexivRangeStateAdapter:
    """
    Experimental adapter:
    Converts Panda/MuJoCo state into a Flexiv-like state range before ForceVLA inference.

    Input layout:
    [pos3, rpy3, gripper1, force_torque6] -> 13D

    Output layout:
    [pos3, rpy3, gripper1, force_torque6, padding1] -> 14D
    """

    def __init__(self, checkpoint_path: str | Path, mode: str = "flexiv_delta_rpy"):
        self.checkpoint_path = Path(checkpoint_path)
        self.mode = mode

        stats_path = self._find_norm_stats()
        data = json.loads(stats_path.read_text())["norm_stats"]["state"]

        self.mean = np.asarray(data["mean"], dtype=np.float32)
        self.std = np.asarray(data["std"], dtype=np.float32)
        if self.mean.size < 13 or self.std.size < 13:
            raise ValueError(
                "ForceVLA state norm stats must have at least 13 dimensions, "
                f"got mean={self.mean.size}, std={self.std.size}"
            )
        self.std = np.where(self.std == 0, 1.0, self.std)

        self.origin_pos = None
        self.origin_rpy = None
        self.origin_gripper = None
        self.origin_ft = None

    def _find_norm_stats(self) -> Path:
        matches = list((self.checkpoint_path / "assets").glob("*/norm_stats.json"))
        if not matches:
            raise FileNotFoundError(f"No norm_stats.json found under {self.checkpoint_path / 'assets'}")
        return matches[0]

    @staticmethod
    def _wrap_angle(x: np.ndarray) -> np.ndarray:
        return (x + np.pi) % (2 * np.pi) - np.pi

    def reset(self) -> None:
        """Forget episode-relative origins."""
        self.origin_pos = None
        self.origin_rpy = None
        self.origin_gripper = None
        self.origin_ft = None

    def adapt_force_torque_history(self, force_torque_history: np.ndarray) -> np.ndarray:
        """Apply the same episode-relative mapping to a ``[K, 6]`` wrench history."""
        history = np.asarray(force_torque_history, dtype=np.float32)
        if history.ndim != 2 or history.shape[1] != 6:
            raise ValueError(f"force_torque_history must have shape (K, 6), got {history.shape}")
        if self.origin_ft is None:
            raise RuntimeError("adapt() must establish the episode origin before adapting history")

        delta_ft = history - self.origin_ft[None, :]
        delta_ft = np.clip(delta_ft, -2 * self.std[7:13], 2 * self.std[7:13])
        return (self.mean[7:13] + delta_ft).astype(np.float32)

    def adapt(self, forcevla_obs: dict) -> np.ndarray:
        raw = np.asarray(forcevla_obs["state"], dtype=np.float32).reshape(-1)
        if raw.size < 13:
            raise ValueError(
                f"ForceVLA raw state must be [xyz, rpy, gripper, F/T] with at least 13 elements, got {raw.size}"
            )

        pos = np.asarray(forcevla_obs.get("eef_pos", raw[:3]), dtype=np.float32).reshape(-1)[:3]
        rpy = np.asarray(forcevla_obs.get("eef_rpy", raw[3:6]), dtype=np.float32).reshape(-1)[:3]
        gripper = raw[6:7]
        ft = np.asarray(forcevla_obs.get("force_torque", raw[7:13]), dtype=np.float32).reshape(-1)[:6]
        if pos.size != 3 or rpy.size != 3 or gripper.size != 1 or ft.size != 6:
            raise ValueError(
                "Expected pos3, rpy3, gripper1 and force_torque6; got "
                f"pos={pos.shape}, rpy={rpy.shape}, gripper={gripper.shape}, ft={ft.shape}"
            )

        if self.origin_pos is None:
            self.origin_pos = pos.copy()
            self.origin_rpy = rpy.copy()
            self.origin_gripper = gripper.copy()
            self.origin_ft = ft.copy()

        delta_pos = pos - self.origin_pos
        delta_rpy = self._wrap_angle(rpy - self.origin_rpy)
        delta_gripper = gripper - self.origin_gripper
        delta_ft = ft - self.origin_ft

        # Clip deltas so the adapted state stays near the Flexiv training distribution.
        delta_pos = np.clip(delta_pos, -2 * self.std[:3], 2 * self.std[:3])
        delta_rpy = np.clip(delta_rpy, -2 * self.std[3:6], 2 * self.std[3:6])
        delta_gripper = np.clip(delta_gripper, -2 * self.std[6:7], 2 * self.std[6:7])
        delta_ft = np.clip(delta_ft, -2 * self.std[7:13], 2 * self.std[7:13])

        adapted = np.zeros(14, dtype=np.float32)
        adapted[0:3] = self.mean[0:3] + delta_pos
        adapted[3:6] = self.mean[3:6] + delta_rpy
        adapted[6:7] = self.mean[6:7] + delta_gripper
        adapted[7:13] = self.mean[7:13] + delta_ft
        adapted[13] = 0.0

        return adapted.astype(np.float32)
