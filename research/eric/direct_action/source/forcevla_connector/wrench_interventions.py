"""Public policy-boundary wrappers for deterministic wrench interventions.

These interventions are negative controls for testing whether a policy's
performance depends on temporally aligned force / torque measurements. The
wrapper accepts and emits only the canonical ``connector_insertion_v1`` policy
observation.  Evaluator-only or simulator ground-truth fields are rejected
before the wrapped policy is called.

Interventions modify both wrench representations exposed by the public
contract: ``state[7:13]`` and ``wrench_history``.  Timestamps remain attached
to their observation time slots, so shuffling or delaying the values destroys
their temporal alignment without creating invalid or non-monotonic times.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np

from forcevla_connector.protocol import POLICY_ACTION_SCHEMA
from forcevla_connector.protocol import POLICY_STATE_SCHEMA
from forcevla_connector.protocol import WRENCH_SCHEMA
from forcevla_connector.protocol import validate_policy_observation

STATE_WRENCH_SLICE = slice(7, 13)


class WrenchInterventionMode(StrEnum):
    """Supported deterministic policy-input interventions."""

    NORMAL = "normal"
    ZERO = "zero"
    TIME_SHUFFLE = "time_shuffle"
    SIGN_FLIP = "sign_flip"
    DELAY = "delay"


@dataclass(frozen=True)
class WrenchInterventionConfig:
    """Configuration for one episode-level wrench intervention.

    ``seed`` controls only the time-shuffle permutation.  ``delay_frames`` is
    a causal sample delay; missing samples at the left boundary are filled by
    the oldest available wrench instead of using future information.
    """

    mode: WrenchInterventionMode | str = WrenchInterventionMode.NORMAL
    seed: int = 0
    delay_frames: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", WrenchInterventionMode(self.mode))
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("seed must be a non-negative integer")
        if not 0 <= int(self.seed) < 2**64:
            raise ValueError("seed must be in [0, 2**64)")
        if isinstance(self.delay_frames, bool) or not isinstance(self.delay_frames, (int, np.integer)):
            raise TypeError("delay_frames must be a positive integer")
        if int(self.delay_frames) < 1:
            raise ValueError("delay_frames must be a positive integer")


class CanonicalPolicy(Protocol):
    """Minimal policy interface at the public connector-contract boundary."""

    def reset(self) -> None: ...

    def act(self, observation: Mapping[str, Any]) -> Any: ...


def _copy_public_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the exact public observation without retaining caller-owned arrays."""
    validate_policy_observation(observation)

    # Keep this construction explicit.  A future validator change cannot make
    # an extra evaluator field silently flow through this boundary.
    copied: dict[str, Any] = {
        "state": POLICY_STATE_SCHEMA.validate(observation["state"]).copy(),
        "wrench_history": WRENCH_SCHEMA.validate(
            observation["wrench_history"],
            allow_leading_dimensions=True,
        ).copy(),
        "wrench_timestamps_s": np.asarray(
            observation["wrench_timestamps_s"],
            dtype=np.float64,
        ).copy(),
        "images": {
            str(camera_name): np.asarray(image, dtype=np.uint8).copy()
            for camera_name, image in observation["images"].items()
        },
        "language_instruction": str(observation["language_instruction"]),
        "observation_timestamp_s": float(observation["observation_timestamp_s"]),
    }
    if "proprioception_timestamp_s" in observation:
        copied["proprioception_timestamp_s"] = float(observation["proprioception_timestamp_s"])

    return copied


class WrenchObservationIntervention:
    """Apply one reproducible wrench negative control to canonical observations."""

    def __init__(self, config: WrenchInterventionConfig | WrenchInterventionMode | str):
        if isinstance(config, WrenchInterventionConfig):
            self.config = config
        else:
            self.config = WrenchInterventionConfig(mode=config)

    @property
    def intervention_id(self) -> str:
        """Stable label suitable for an external policy / result identifier."""
        if self.config.mode is WrenchInterventionMode.TIME_SHUFFLE:
            return f"wrench_time_shuffle_seed_{int(self.config.seed)}"
        if self.config.mode is WrenchInterventionMode.DELAY:
            return f"wrench_delay_{int(self.config.delay_frames)}_frames"
        return f"wrench_{self.config.mode.value}"

    def _time_permutation(self, history_length: int) -> np.ndarray:
        if history_length <= 1:
            return np.arange(history_length)
        seed_sequence = np.random.SeedSequence(
            entropy=int(self.config.seed),
            spawn_key=(history_length,),
        )
        permutation = np.random.default_rng(seed_sequence).permutation(history_length)

        # Guarantee that the current time slot receives a non-current sample.
        # This avoids a nominal "shuffle" leaving the policy's current wrench
        # untouched merely because of one random fixed point.
        if permutation[-1] == history_length - 1:
            permutation[0], permutation[-1] = permutation[-1], permutation[0]
        return permutation

    def apply(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        """Return a validated, independently owned public observation copy."""
        result = _copy_public_observation(observation)
        state = result["state"]
        history = result["wrench_history"]
        mode = self.config.mode

        if mode is WrenchInterventionMode.NORMAL:
            pass
        elif mode is WrenchInterventionMode.ZERO:
            state[STATE_WRENCH_SLICE] = 0.0
            history.fill(0.0)
        elif mode is WrenchInterventionMode.SIGN_FLIP:
            state[STATE_WRENCH_SLICE] *= -1.0
            history *= -1.0
        elif mode is WrenchInterventionMode.TIME_SHUFFLE:
            history = history[self._time_permutation(history.shape[0])].copy()
            result["wrench_history"] = history
            state[STATE_WRENCH_SLICE] = history[-1]
        elif mode is WrenchInterventionMode.DELAY:
            delayed = np.empty_like(history)
            delay = min(int(self.config.delay_frames), history.shape[0])
            delayed[:delay] = history[0]
            if delay < history.shape[0]:
                delayed[delay:] = history[:-delay]
            result["wrench_history"] = delayed
            state[STATE_WRENCH_SLICE] = delayed[-1]
        else:  # pragma: no cover - enum construction makes this unreachable
            raise AssertionError(f"unhandled wrench intervention: {mode}")

        validate_policy_observation(result)
        return result


class WrenchInterventionPolicy:
    """Run a policy behind the validated public boundary and one intervention."""

    def __init__(
        self,
        policy: CanonicalPolicy,
        intervention: WrenchObservationIntervention | WrenchInterventionConfig | WrenchInterventionMode | str,
    ):
        self.policy = policy
        if isinstance(intervention, WrenchObservationIntervention):
            self.intervention = intervention
        else:
            self.intervention = WrenchObservationIntervention(intervention)

    @property
    def intervention_id(self) -> str:
        return self.intervention.intervention_id

    def reset(self) -> None:
        self.policy.reset()

    def act(self, observation: Mapping[str, Any]) -> np.ndarray:
        public_observation = self.intervention.apply(observation)
        action = self.policy.act(public_observation)
        return POLICY_ACTION_SCHEMA.validate(action).copy()
