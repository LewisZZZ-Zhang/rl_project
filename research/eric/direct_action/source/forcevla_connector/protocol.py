"""Simulator-independent contract for ``connector_insertion_v1``.

This module deliberately imports neither MuJoCo nor robosuite. It defines the
stable public boundary for one task, ForceVLA Connector Insertion:

* a lazy task descriptor whose implementation locations are strings,
* canonical policy state, action, and wrench layouts,
* an explicit boundary between policy observations and evaluator-only data,
* independent deterministic randomization streams, and
* reproducible evaluation scales and seed splits.

All positions use metres, angles use radians, force uses newtons, torque uses
newton-metres, and time uses seconds unless a field explicitly says otherwise.
Changing field order or seed-domain keys requires a new contract major version.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any

import numpy as np

CONTRACT_ID = "connector_insertion_v1"
SCHEMA_REVISION = "1.2.0"
DISPLAY_NAME = "ForceVLA Connector Insertion"
LANGUAGE_INSTRUCTION = (
    "pick up the probe, lower it gently into the socket, stop at light contact, hold still, then release"
)

TASK_ID = CONTRACT_ID

# Keep implementation paths in one place.  The public contract can therefore
# be imported in dataset / policy processes without importing a simulator, and
# a task implementation can be renamed without changing the descriptor shape.
SPEC_MODULE = "forcevla_connector.spec"
ENVIRONMENT_MODULE = "forcevla_connector.environment"
ENVIRONMENT_CLASS = "ConnectorInsertionEnv"
EVALUATION_MODULE = "forcevla_connector.evaluation"


@dataclass(frozen=True)
class TaskDescriptor:
    """Discoverable metadata for connector insertion; no simulator import."""

    task_id: str
    implementation_version: str
    display_name: str
    language_instruction: str
    spec_module: str
    environment_module: str
    environment_class: str
    evaluator_module: str
    policy_camera_names: tuple[str, ...]
    privileged_state_fields: tuple[str, ...]

    @property
    def environment_qualified_name(self) -> str:
        return f"{self.environment_module}.{self.environment_class}"

    @property
    def privileged_fields(self) -> frozenset[str]:
        return frozenset(self.privileged_state_fields)


TASK_DESCRIPTOR = TaskDescriptor(
    task_id=TASK_ID,
    implementation_version="hidden_contact_stop_v1.5",
    display_name=DISPLAY_NAME,
    language_instruction=LANGUAGE_INSTRUCTION,
    spec_module=SPEC_MODULE,
    environment_module=ENVIRONMENT_MODULE,
    environment_class=ENVIRONMENT_CLASS,
    evaluator_module=EVALUATION_MODULE,
    policy_camera_names=("insertion_front", "robot0_eye_in_hand"),
    privileged_state_fields=(
        "final_depth_m",
        "final_lateral_error_m",
        "final_angle_deg",
        "success_dwell_steps",
        "fixture_pose",
        "estimated_fixture_pose",
        "connector_dimensions",
        "contact_pairs",
        "connector_physically_grasped",
        "geometry_success",
        "task_success",
        "insertion_depth",
        "soft_pad_height",
        "soft_pad_rest_surface_depth",
        "soft_pad_surface_depth",
        "soft_pad_compression",
        "soft_pad_maximum_compression",
        "soft_pad_compression_fraction",
        "soft_pad_compression_rate",
        "soft_pad_contact",
        "soft_pad_contact_force_world",
    ),
)


@dataclass(frozen=True)
class VectorField:
    """One scalar in a fixed-order vector interface."""

    name: str
    index: int
    unit: str
    frame: str
    description: str


@dataclass(frozen=True)
class VectorSchema:
    """Fixed trailing-dimension schema for numpy-compatible vectors."""

    name: str
    fields: tuple[VectorField, ...]
    dtype: str = "float32"
    semantics: str = ""

    @property
    def size(self) -> int:
        return len(self.fields)

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    def validate(self, value: Any, *, allow_leading_dimensions: bool = False) -> np.ndarray:
        """Return a float32 view/copy after shape and finite-value validation."""
        array = np.asarray(value)
        if array.ndim == 0:
            raise ValueError(f"{self.name} must be a vector, got scalar")
        if not allow_leading_dimensions and array.ndim != 1:
            raise ValueError(f"{self.name} must have shape ({self.size},), got {array.shape}")
        if array.shape[-1] != self.size:
            raise ValueError(f"{self.name} trailing dimension must be {self.size}, got {array.shape}")
        try:
            finite = np.isfinite(array).all()
        except TypeError as exc:
            raise ValueError(f"{self.name} must contain numeric values") from exc
        if not finite:
            raise ValueError(f"{self.name} must contain only finite values")
        return array.astype(np.float32, copy=False)


WRENCH_SCHEMA = VectorSchema(
    name="tool_wrench",
    semantics="tare-compensated reaction wrench expressed in the tool sensor frame",
    fields=(
        VectorField("force_x", 0, "N", "tool_sensor", "reaction force along tool +X"),
        VectorField("force_y", 1, "N", "tool_sensor", "reaction force along tool +Y"),
        VectorField("force_z", 2, "N", "tool_sensor", "reaction force along tool +Z"),
        VectorField("torque_x", 3, "N m", "tool_sensor", "reaction torque about tool +X"),
        VectorField("torque_y", 4, "N m", "tool_sensor", "reaction torque about tool +Y"),
        VectorField("torque_z", 5, "N m", "tool_sensor", "reaction torque about tool +Z"),
    ),
)

POLICY_STATE_SCHEMA = VectorSchema(
    name="policy_state",
    semantics=(
        "current end-effector site pose in the MuJoCo world frame, gripper position, and tared wrench; "
        "RPY is static-axis XYZ"
    ),
    fields=(
        VectorField("eef_x", 0, "m", "mujoco_world", "end-effector site position X"),
        VectorField("eef_y", 1, "m", "mujoco_world", "end-effector site position Y"),
        VectorField("eef_z", 2, "m", "mujoco_world", "end-effector site position Z"),
        VectorField("eef_roll", 3, "rad", "mujoco_world", "end-effector site static-XYZ roll"),
        VectorField("eef_pitch", 4, "rad", "mujoco_world", "end-effector site static-XYZ pitch"),
        VectorField("eef_yaw", 5, "rad", "mujoco_world", "end-effector site static-XYZ yaw"),
        VectorField(
            "gripper_position",
            6,
            "m",
            "gripper",
            "first Panda finger joint position; not full aperture and not grip force",
        ),
        *tuple(
            VectorField(field.name, field.index + 7, field.unit, field.frame, field.description)
            for field in WRENCH_SCHEMA.fields
        ),
    ),
)

POLICY_ACTION_SCHEMA = VectorSchema(
    name="policy_action",
    semantics=(
        "absolute end-effector site target in the MuJoCo world frame plus normalized gripper command; "
        "an execution adapter converts this target to controller-native deltas"
    ),
    fields=(
        VectorField("target_eef_x", 0, "m", "mujoco_world", "absolute target position X"),
        VectorField("target_eef_y", 1, "m", "mujoco_world", "absolute target position Y"),
        VectorField("target_eef_z", 2, "m", "mujoco_world", "absolute target position Z"),
        VectorField("target_eef_roll", 3, "rad", "mujoco_world", "absolute static-XYZ roll"),
        VectorField("target_eef_pitch", 4, "rad", "mujoco_world", "absolute static-XYZ pitch"),
        VectorField("target_eef_yaw", 5, "rad", "mujoco_world", "absolute static-XYZ yaw"),
        VectorField("gripper_command", 6, "normalized", "gripper", "command in [-1, 1]"),
    ),
)

# Canonical observations intentionally exclude task-frame ground truth and
# simulator contact state. Images are a mapping from descriptor camera names
# to RGB uint8 HxWx3 arrays.
POLICY_OBSERVATION_REQUIRED_FIELDS = frozenset(
    {
        "state",
        "wrench_history",
        "wrench_timestamps_s",
        "images",
        "language_instruction",
        "observation_timestamp_s",
    }
)
POLICY_OBSERVATION_OPTIONAL_FIELDS = frozenset({"proprioception_timestamp_s"})
POLICY_OBSERVATION_FIELDS = POLICY_OBSERVATION_REQUIRED_FIELDS | POLICY_OBSERVATION_OPTIONAL_FIELDS

_EVALUATOR_ONLY_FIELDS = frozenset(
    {
        "contract_id",
        "schema_revision",
        "task_id",
        "policy_id",
        "episode_seed",
        "domain_seeds",
        "success",
        "termination_reason",
        "steps",
        "simulated_seconds",
        "peak_force_n",
        "p95_force_n",
        "peak_torque_nm",
        "p95_torque_nm",
        "overload_impulse_ns",
        "contact_fraction",
        "saturated_action_fraction",
        "task_metrics",
        "ground_truth",
        "privileged_metrics",
    }
)
PRIVILEGED_OBSERVATION_FIELDS = _EVALUATOR_ONLY_FIELDS | TASK_DESCRIPTOR.privileged_fields


def _finite_float(value: Any, name: str) -> float:
    """Return one finite scalar used by the observation timestamp contract."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _privileged_paths(value: Any, path: str = "") -> tuple[str, ...]:
    matches: list[str] = []
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            child_path = f"{path}.{key}" if path else key
            if key in PRIVILEGED_OBSERVATION_FIELDS or key.startswith(("ground_truth_", "privileged_")):
                matches.append(child_path)
            matches.extend(_privileged_paths(child, child_path))
    return tuple(matches)


def privileged_paths_in(value: Any) -> tuple[str, ...]:
    """Return evaluator-only mapping paths found in an arbitrary value."""
    return tuple(sorted(set(_privileged_paths(value))))


def validate_policy_observation(observation: Mapping[str, Any]) -> None:
    """Validate the public policy input and reject direct or nested leakage."""
    if not isinstance(observation, Mapping):
        raise TypeError("policy observation must be a mapping")

    leaked = privileged_paths_in(observation)
    if leaked:
        raise ValueError(f"policy observation contains privileged fields: {', '.join(leaked)}")

    keys = frozenset(str(key) for key in observation)
    missing = POLICY_OBSERVATION_REQUIRED_FIELDS - keys
    unexpected = keys - POLICY_OBSERVATION_FIELDS
    if missing:
        raise ValueError(f"policy observation is missing fields: {', '.join(sorted(missing))}")
    if unexpected:
        raise ValueError(f"policy observation has unknown fields: {', '.join(sorted(unexpected))}")

    POLICY_STATE_SCHEMA.validate(observation["state"])
    history = WRENCH_SCHEMA.validate(observation["wrench_history"], allow_leading_dimensions=True)
    if history.ndim != 2 or history.shape[0] < 1:
        raise ValueError(f"wrench_history must have shape (K, 6) with K >= 1, got {history.shape}")

    timestamps = np.asarray(observation["wrench_timestamps_s"], dtype=np.float64)
    if timestamps.shape != (history.shape[0],) or not np.isfinite(timestamps).all():
        raise ValueError("wrench_timestamps_s must be a finite vector with one timestamp per wrench frame")
    if timestamps.size > 1 and not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("wrench_timestamps_s must be strictly increasing")

    observation_time = _finite_float(observation["observation_timestamp_s"], "observation_timestamp_s")
    if observation_time + 1e-9 < float(timestamps[-1]):
        raise ValueError("observation_timestamp_s cannot precede the newest wrench sample")
    if "proprioception_timestamp_s" in observation:
        _finite_float(observation["proprioception_timestamp_s"], "proprioception_timestamp_s")

    language = observation["language_instruction"]
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language_instruction must be a non-empty string")

    images = observation["images"]
    if not isinstance(images, Mapping) or not images:
        raise ValueError("images must be a non-empty camera-name mapping")
    for camera_name, image in images.items():
        if not isinstance(camera_name, str) or not camera_name:
            raise ValueError("image camera names must be non-empty strings")
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError(f"image {camera_name!r} must be an RGB uint8 HxWx3 array")


class RandomizationDomain(StrEnum):
    GEOMETRY = "geometry"
    DYNAMICS = "dynamics"
    SENSOR = "sensor"
    VISION = "vision"
    CONTROL = "control"


# Explicit, permanent spawn keys make streams independent of enum iteration
# order and prevent a future domain from shifting existing random sequences.
RANDOMIZATION_DOMAIN_SPAWN_KEYS: Mapping[RandomizationDomain, int] = {
    RandomizationDomain.GEOMETRY: 101,
    RandomizationDomain.DYNAMICS: 211,
    RandomizationDomain.SENSOR: 307,
    RandomizationDomain.VISION: 401,
    RandomizationDomain.CONTROL: 503,
}


@dataclass(frozen=True)
class EpisodeSeeds:
    """Serializable child seeds derived from one public episode seed."""

    root: int
    geometry: int
    dynamics: int
    sensor: int
    vision: int
    control: int

    def for_domain(self, domain: RandomizationDomain | str) -> int:
        domain = RandomizationDomain(domain)
        return int(getattr(self, domain.value))

    def to_dict(self) -> dict[str, int]:
        return {
            "root": self.root,
            **{domain.value: self.for_domain(domain) for domain in RandomizationDomain},
        }


def _validate_root_seed(root_seed: int) -> int:
    if isinstance(root_seed, bool) or not isinstance(root_seed, (int, np.integer)):
        raise TypeError("root_seed must be a non-negative integer")
    result = int(root_seed)
    if result < 0 or result >= 2**64:
        raise ValueError("root_seed must be in [0, 2**64)")
    return result


def seed_sequence_for_domain(
    root_seed: int,
    domain: RandomizationDomain | str,
) -> np.random.SeedSequence:
    """Create one order-independent NumPy seed stream for an episode domain."""
    root_seed = _validate_root_seed(root_seed)
    domain = RandomizationDomain(domain)
    return np.random.SeedSequence(
        entropy=root_seed,
        spawn_key=(RANDOMIZATION_DOMAIN_SPAWN_KEYS[domain],),
    )


def rng_for_domain(
    root_seed: int,
    domain: RandomizationDomain | str,
) -> np.random.Generator:
    """Return a fresh, deterministic generator for exactly one domain."""
    return np.random.default_rng(seed_sequence_for_domain(root_seed, domain))


def _serializable_child_seed(sequence: np.random.SeedSequence) -> int:
    words = sequence.generate_state(2, dtype=np.uint32)
    return (int(words[0]) << 32) | int(words[1])


def split_episode_seed(root_seed: int) -> EpisodeSeeds:
    """Split a public seed into stable geometry/dynamics/sensor/vision/control seeds."""
    root_seed = _validate_root_seed(root_seed)
    children = {
        domain.value: _serializable_child_seed(seed_sequence_for_domain(root_seed, domain))
        for domain in RandomizationDomain
    }
    return EpisodeSeeds(root=root_seed, **children)


@dataclass(frozen=True)
class EvaluationScale:
    """A paired, contiguous root-seed split for connector insertion.

    ``seed_start`` is part of the public evaluation protocol, not a convenient
    CLI default. In particular, the frozen release split must remain disjoint
    from every seed used while developing or tuning a policy.
    """

    name: str
    seeds_per_task: int
    seed_start: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("evaluation scale requires a non-empty name")
        if isinstance(self.seeds_per_task, bool) or not isinstance(self.seeds_per_task, (int, np.integer)):
            raise TypeError("seeds_per_task must be an integer")
        if isinstance(self.seed_start, bool) or not isinstance(self.seed_start, (int, np.integer)):
            raise TypeError("seed_start must be an integer")
        if self.seeds_per_task <= 0 or self.seed_start < 0:
            raise ValueError("evaluation scale requires positive count and non-negative start")
        if self.seed_start + self.seeds_per_task > 2**64:
            raise ValueError("evaluation scale seeds must remain in [0, 2**64)")

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(range(self.seed_start, self.seed_start + self.seeds_per_task))

    def seed_at(self, episode_index: int) -> int:
        """Return the public root seed for a zero-based episode index."""
        if isinstance(episode_index, bool) or not isinstance(episode_index, (int, np.integer)):
            raise TypeError("episode_index must be an integer")
        index = int(episode_index)
        if index < 0 or index >= self.seeds_per_task:
            raise IndexError(f"episode_index must be in [0, {self.seeds_per_task}), got {index}")
        return int(self.seed_start + index)

    def overlaps(self, other: EvaluationScale) -> bool:
        """Return whether two contiguous root-seed intervals overlap."""
        self_stop = self.seed_start + self.seeds_per_task
        other_stop = other.seed_start + other.seeds_per_task
        return bool(self.seed_start < other_stop and other.seed_start < self_stop)

    @property
    def episodes_per_policy(self) -> int:
        """Number of episodes needed for the single insertion contract."""
        return self.seeds_per_task


# Smoke intentionally reuses the first five development episodes: it is a
# cheap engineering check, never held-out evidence.  The release offset is a
# frozen connector-contract constant. Its separate range prevents tuning on
# seeds 0..19 from silently contaminating the final comparison.
DEVELOPMENT_SEED_START = 0
HELD_OUT_RELEASE_SEED_START = 10_000

SMOKE_EVALUATION = EvaluationScale("smoke", seeds_per_task=5, seed_start=DEVELOPMENT_SEED_START)
DEVELOPMENT_EVALUATION = EvaluationScale(
    "development",
    seeds_per_task=20,
    seed_start=DEVELOPMENT_SEED_START,
)
RELEASE_EVALUATION = EvaluationScale(
    "release",
    seeds_per_task=100,
    seed_start=HELD_OUT_RELEASE_SEED_START,
)
EVALUATION_SCALES: Mapping[str, EvaluationScale] = {
    scale.name: scale for scale in (SMOKE_EVALUATION, DEVELOPMENT_EVALUATION, RELEASE_EVALUATION)
}

if DEVELOPMENT_EVALUATION.overlaps(RELEASE_EVALUATION):  # pragma: no cover - import invariant
    raise RuntimeError("development and frozen release root-seed splits must be disjoint")


def evaluation_scale(name: str) -> EvaluationScale:
    """Return a named public split; ``held_out`` is an alias for ``release``."""
    if not isinstance(name, str):
        raise TypeError("evaluation scale name must be a string")
    canonical_name = {"held_out": "release", "held-out": "release"}.get(name, name)
    try:
        return EVALUATION_SCALES[canonical_name]
    except KeyError as exc:
        raise ValueError(f"unknown {CONTRACT_ID} evaluation scale: {name!r}") from exc


def evaluation_seed(name: str, episode_index: int) -> int:
    """Resolve one deterministic public root seed from a split and index."""
    return evaluation_scale(name).seed_at(episode_index)


@dataclass(frozen=True)
class ResolvedEvaluationSplit:
    """Concrete CLI seed selection and its publication status."""

    evaluation_split: str
    seed_start: int
    trials: int
    held_out: bool

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(range(self.seed_start, self.seed_start + self.trials))

    def to_metadata(self) -> dict[str, str | int | bool]:
        return {
            "evaluation_split": self.evaluation_split,
            "seed_start": self.seed_start,
            "trials": self.trials,
            "held_out": self.held_out,
        }


def resolve_evaluation_split(
    *,
    evaluation_scale_name: str | None,
    trials: int | None,
    seed_start: int | None,
) -> ResolvedEvaluationSplit:
    """Resolve optional CLI fields into one deterministic evaluation split.

    With no arguments, the development split is selected.  A named split owns
    both its trial count and seed start; explicitly supplied values may repeat
    those values but may not override them.  Without a named split, explicit
    values inherit missing development defaults and are classified by exact
    match, otherwise as ``custom``.
    """
    if trials is not None:
        if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)):
            raise TypeError("trials must be an integer")
        if int(trials) <= 0:
            raise ValueError("trials must be positive")
        trials = int(trials)
    if seed_start is not None:
        seed_start = _validate_root_seed(seed_start)

    if evaluation_scale_name is not None:
        selected_scale = evaluation_scale(evaluation_scale_name)
        if trials is not None and trials != selected_scale.seeds_per_task:
            raise ValueError(
                f"--trials={trials} conflicts with --evaluation-scale "
                f"{selected_scale.name!r}; expected {selected_scale.seeds_per_task}"
            )
        if seed_start is not None and seed_start != selected_scale.seed_start:
            raise ValueError(
                f"--seed-start={seed_start} conflicts with --evaluation-scale "
                f"{selected_scale.name!r}; expected {selected_scale.seed_start}"
            )
        return ResolvedEvaluationSplit(
            evaluation_split=selected_scale.name,
            seed_start=selected_scale.seed_start,
            trials=selected_scale.seeds_per_task,
            held_out=selected_scale is RELEASE_EVALUATION,
        )

    resolved_trials = DEVELOPMENT_EVALUATION.seeds_per_task if trials is None else trials
    resolved_start = DEVELOPMENT_EVALUATION.seed_start if seed_start is None else seed_start
    if resolved_start + resolved_trials > 2**64:
        raise ValueError("evaluation seeds must remain in [0, 2**64)")
    exact_scale = next(
        (
            scale
            for scale in EVALUATION_SCALES.values()
            if scale.seed_start == resolved_start and scale.seeds_per_task == resolved_trials
        ),
        None,
    )
    return ResolvedEvaluationSplit(
        evaluation_split="custom" if exact_scale is None else exact_scale.name,
        seed_start=resolved_start,
        trials=resolved_trials,
        held_out=exact_scale is RELEASE_EVALUATION,
    )


def task_descriptor(task_id: str = TASK_ID) -> TaskDescriptor:
    """Return the singleton descriptor, rejecting any other task identifier."""
    if task_id != TASK_ID:
        raise ValueError(f"unknown {CONTRACT_ID} task: {task_id!r}")
    return TASK_DESCRIPTOR
