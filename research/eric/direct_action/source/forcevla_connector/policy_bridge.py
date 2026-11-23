"""Pure NumPy bridge between connector observations and checkpoint inputs.

This module deliberately imports neither MuJoCo nor robosuite.  Simulator
runners provide explicit robot state, images, wrench samples, and timestamps;
the bridge owns only temporal buffering and schema-safe data conversion.

The history buffer left-pads a short episode prefix by repeating its oldest
available wrench.  Synthetic padding timestamps are spaced by
``pad_interval_s`` immediately before the oldest real timestamp.  This keeps
the output length fixed and its timestamps strictly increasing without using
future wrench values.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from forcevla_connector.protocol import POLICY_STATE_SCHEMA
from forcevla_connector.protocol import WRENCH_SCHEMA
from forcevla_connector.protocol import validate_policy_observation

STATE_WRENCH_SLICE = slice(7, 13)


def _finite_timestamp(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


class WrenchHistoryBuffer:
    """Fixed-length causal buffer for timestamped six-axis wrench samples.

    ``reset()`` clears all episode state.  It may optionally install one first
    sample by providing both ``initial_wrench`` and ``timestamp_s``.  Until at
    least one sample exists, ``snapshot()`` raises instead of fabricating an
    unknown wrench.  A short non-empty history is left-padded as described in
    the module docstring.
    """

    def __init__(self, history_length: int, *, pad_interval_s: float):
        self.history_length = _positive_integer(history_length, "history_length")
        self.pad_interval_s = _finite_timestamp(pad_interval_s, "pad_interval_s")
        if self.pad_interval_s <= 0.0:
            raise ValueError("pad_interval_s must be positive")
        self._samples: deque[np.ndarray] = deque(maxlen=self.history_length)
        self._timestamps_s: deque[float] = deque(maxlen=self.history_length)

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def initialized(self) -> bool:
        return bool(self._samples)

    @property
    def newest_timestamp_s(self) -> float:
        if not self._timestamps_s:
            raise RuntimeError("wrench history is empty")
        return self._timestamps_s[-1]

    def reset(
        self,
        *,
        initial_wrench: Any | None = None,
        timestamp_s: Any | None = None,
    ) -> None:
        """Clear the episode, optionally adding exactly one initial sample."""
        self._samples.clear()
        self._timestamps_s.clear()
        if (initial_wrench is None) != (timestamp_s is None):
            raise ValueError("initial_wrench and timestamp_s must be provided together")
        if initial_wrench is not None:
            self.append(initial_wrench, timestamp_s=timestamp_s)

    def append(self, wrench: Any, *, timestamp_s: Any) -> None:
        """Append an independently owned sample at a strictly newer time."""
        if np.asarray(wrench).shape != (WRENCH_SCHEMA.size,):
            raise ValueError(f"wrench must have shape ({WRENCH_SCHEMA.size},), got {np.asarray(wrench).shape}")
        sample = WRENCH_SCHEMA.validate(wrench).copy()
        timestamp = _finite_timestamp(timestamp_s, "timestamp_s")
        if self._timestamps_s and timestamp <= self._timestamps_s[-1]:
            raise ValueError(
                f"wrench timestamps must be strictly increasing; new={timestamp}, newest={self._timestamps_s[-1]}"
            )
        self._samples.append(sample)
        self._timestamps_s.append(timestamp)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return independent ``float32[K,6]`` and ``float64[K]`` arrays."""
        if not self._samples:
            raise RuntimeError("cannot snapshot an empty wrench history")

        history = np.stack(tuple(self._samples), axis=0).astype(np.float32, copy=False)
        timestamps = np.asarray(tuple(self._timestamps_s), dtype=np.float64)
        missing = self.history_length - history.shape[0]
        if missing:
            padding = np.repeat(history[:1], missing, axis=0)
            padding_times = timestamps[0] - self.pad_interval_s * np.arange(missing, 0, -1, dtype=np.float64)
            history = np.concatenate((padding, history), axis=0)
            timestamps = np.concatenate((padding_times, timestamps), axis=0)

        if not np.isfinite(timestamps).all():
            raise ValueError("padded wrench timestamps must remain finite")
        if timestamps.size > 1 and not np.all(np.diff(timestamps) > 0.0):
            raise RuntimeError("internal error: wrench timestamps are not strictly increasing")
        return history.copy(), timestamps.copy()


def _camera_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def build_canonical_policy_observation(
    *,
    state: Any,
    wrench_history: Any,
    wrench_timestamps_s: Any,
    main_image: Any,
    wrist_image: Any,
    main_camera_name: str,
    wrist_camera_name: str,
    language_instruction: str,
    observation_timestamp_s: Any,
    proprioception_timestamp_s: Any | None = None,
) -> dict[str, Any]:
    """Construct and validate one exact ``connector_insertion_v1`` observation.

    The current wrench in ``state[7:13]`` must equal the newest history sample.
    Rejecting a mismatch prevents an intervention or checkpoint adapter from
    receiving two contradictory versions of the current sensor reading.
    """
    main_name = _camera_name(main_camera_name, "main_camera_name")
    wrist_name = _camera_name(wrist_camera_name, "wrist_camera_name")
    if main_name == wrist_name:
        raise ValueError("main_camera_name and wrist_camera_name must be distinct")

    state_array = POLICY_STATE_SCHEMA.validate(state).copy()
    history_array = WRENCH_SCHEMA.validate(wrench_history, allow_leading_dimensions=True).copy()
    if history_array.ndim != 2 or history_array.shape[0] < 1:
        raise ValueError(f"wrench_history must have shape (K, 6) with K >= 1, got {history_array.shape}")
    if not np.allclose(
        state_array[STATE_WRENCH_SLICE],
        history_array[-1],
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("state wrench must match the newest wrench_history sample")

    observation: dict[str, Any] = {
        "state": state_array,
        "wrench_history": history_array,
        "wrench_timestamps_s": np.asarray(wrench_timestamps_s, dtype=np.float64).copy(),
        "images": {
            main_name: np.asarray(main_image).copy(),
            wrist_name: np.asarray(wrist_image).copy(),
        },
        "language_instruction": language_instruction,
        "observation_timestamp_s": _finite_timestamp(
            observation_timestamp_s,
            "observation_timestamp_s",
        ),
    }
    if proprioception_timestamp_s is not None:
        observation["proprioception_timestamp_s"] = _finite_timestamp(
            proprioception_timestamp_s,
            "proprioception_timestamp_s",
        )

    validate_policy_observation(observation)
    return observation


def canonical_observation_to_checkpoint_input(
    observation: Mapping[str, Any],
    *,
    main_camera_name: str,
    wrist_camera_name: str,
) -> dict[str, Any]:
    """Whitelist-copy a canonical observation into legacy CheckpointPolicy keys.

    Timestamps remain a runner-side audit signal because current ForceVLA
    checkpoints do not consume them.  No other canonical, unknown, or
    evaluator-only fields are forwarded.
    """
    validate_policy_observation(observation)
    main_name = _camera_name(main_camera_name, "main_camera_name")
    wrist_name = _camera_name(wrist_camera_name, "wrist_camera_name")
    if main_name == wrist_name:
        raise ValueError("main_camera_name and wrist_camera_name must be distinct")

    images = observation["images"]
    missing = [name for name in (main_name, wrist_name) if name not in images]
    if missing:
        raise ValueError(f"canonical observation is missing checkpoint cameras: {', '.join(missing)}")

    return {
        "state": POLICY_STATE_SCHEMA.validate(observation["state"]).copy(),
        "force_torque_history": WRENCH_SCHEMA.validate(
            observation["wrench_history"],
            allow_leading_dimensions=True,
        ).copy(),
        "image": np.asarray(images[main_name], dtype=np.uint8).copy(),
        "wrist_image": np.asarray(images[wrist_name], dtype=np.uint8).copy(),
        "prompt": str(observation["language_instruction"]),
    }
