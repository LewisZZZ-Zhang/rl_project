"""
Load a trained ForceVLA/OpenPI checkpoint for connector-insertion rollouts.

Requires Python 3.11+, the OpenPI training dependencies, and JAX. The compact
MuJoCo-only environment is sufficient for simulation and telemetry, but not
for loading a learned checkpoint.

Dummy-image inference is API verification only — not real policy evaluation.
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from forcevla_connector.action_adapter import action_from_policy_output

DUMMY_IMAGE_HWC = (480, 640, 3)
FORCE_TORQUE_STATE_SLICE = slice(7, 13)


def build_policy_state(
    state: Any,
    force_torque_history: Any | None,
    *,
    state_history_len: int,
) -> np.ndarray:
    """Build the state shape expected by current or temporal ForceVLA checkpoints.

    Current checkpoints consume ``[state_dim]``. Temporal checkpoints consume
    ``[K, state_dim]`` and read wrench history from columns 7:13. The MuJoCo
    adapter currently records only wrench history, so its current proprioceptive
    values are repeated across K and the measured wrench history is inserted.
    Callers that already provide full state history keep those historical
    proprioceptive values.
    """
    if state_history_len < 1:
        raise ValueError(f"state_history_len must be >= 1, got {state_history_len}")

    state_array = np.asarray(state, dtype=np.float32)
    if state_array.ndim not in (1, 2):
        raise ValueError(f"state must have shape (D,) or (K, D), got {state_array.shape}")

    if state_history_len == 1:
        # Preserve compatibility if a caller happens to supply history to a
        # non-temporal checkpoint: only its newest frame is current state.
        return (state_array if state_array.ndim == 1 else state_array[-1]).copy()

    if state_array.shape[-1] < FORCE_TORQUE_STATE_SLICE.stop:
        raise ValueError(
            f"Temporal ForceVLA state must contain [xyz, rpy, gripper, F/T] (at least 13 dims), got {state_array.shape}"
        )

    if state_array.ndim == 1:
        state_history = np.repeat(state_array[None, :], state_history_len, axis=0)
    else:
        if state_array.shape[0] < state_history_len:
            raise ValueError(
                f"State history has {state_array.shape[0]} frames, but checkpoint expects {state_history_len}"
            )
        state_history = state_array[-state_history_len:].copy()

    if force_torque_history is None:
        raise ValueError(
            f"Temporal ForceVLA checkpoint requires force_torque_history with shape ({state_history_len}, 6)"
        )
    wrench_history = np.asarray(force_torque_history, dtype=np.float32)
    if wrench_history.ndim != 2 or wrench_history.shape[1] != 6:
        raise ValueError(f"force_torque_history must have shape (K, 6), got {wrench_history.shape}")
    if wrench_history.shape[0] < state_history_len:
        raise ValueError(
            f"force_torque_history has {wrench_history.shape[0]} frames, but checkpoint expects {state_history_len}"
        )

    state_history[:, FORCE_TORQUE_STATE_SLICE] = wrench_history[-state_history_len:]
    return state_history.astype(np.float32, copy=False)


def _expected_state_history_len(train_config: Any) -> int:
    """Resolve and cross-check the temporal length recorded in a train config."""
    data_history_len = int(getattr(train_config.data, "state_history_len", 1))
    if data_history_len < 1:
        raise ValueError(f"data.state_history_len must be >= 1, got {data_history_len}")

    model_history_len = getattr(train_config.model, "force_history_len", None)
    if model_history_len is None:
        if data_history_len != 1:
            raise ValueError(
                "Temporal checkpoint config is inconsistent: data requests "
                f"state_history_len={data_history_len}, but the model has no force_history_len"
            )
        return 1

    model_history_len = int(model_history_len)
    if model_history_len < 1:
        raise ValueError(f"model.force_history_len must be >= 1, got {model_history_len}")
    if data_history_len != model_history_len:
        raise ValueError(
            "Temporal checkpoint config is inconsistent: "
            f"data.state_history_len={data_history_len}, "
            f"model.force_history_len={model_history_len}"
        )
    return model_history_len


def _require_openpi():
    try:
        from openpi.policies.policy_config import create_trained_policy  # noqa: PLC0415
        from openpi.training import config as openpi_config  # noqa: PLC0415
    except ImportError as e:
        raise ImportError(
            "OpenPI is not available in this Python environment. "
            "Use Python 3.11+, install the repo (e.g. `uv sync` or `pip install -e .` "
            "with JAX for your platform), and set PYTHONPATH=src if needed. "
            f"Original error: {e!r}"
        ) from e
    return openpi_config, create_trained_policy


def forcevla_obs_to_policy_input(
    forcevla_obs: dict[str, Any],
    *,
    use_dummy_images: bool = False,
    state_history_len: int = 1,
) -> dict[str, Any]:
    """Map adapter observation to keys expected by Forcevla_inputs / Policy.infer."""
    state = build_policy_state(
        forcevla_obs["state"],
        forcevla_obs.get("force_torque_history"),
        state_history_len=state_history_len,
    )
    prompt = forcevla_obs.get("prompt") or forcevla_obs.get("language") or ""

    policy_in: dict[str, Any] = {
        "state": state,
        "prompt": str(prompt),
    }

    if use_dummy_images:
        # Dry-run only — not real camera data.
        policy_in["image"] = np.zeros(DUMMY_IMAGE_HWC, dtype=np.uint8)
        policy_in["wrist_image"] = np.zeros(DUMMY_IMAGE_HWC, dtype=np.uint8)
    else:
        if forcevla_obs.get("image") is None or forcevla_obs.get("wrist_image") is None:
            raise ValueError("use_dummy_images=False but adapter obs has no real image/wrist_image")
        policy_in["image"] = forcevla_obs["image"]
        policy_in["wrist_image"] = forcevla_obs["wrist_image"]

    return policy_in


def extract_first_action(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions)
    if actions.ndim == 2 and actions.shape[-1] >= 7:
        return actions[0, :7]
    if actions.ndim == 1 and actions.shape[0] >= 7:
        return actions[:7]
    raise ValueError(f"Unexpected actions shape {actions.shape}; expected (H, 7) or (7,)")


class CheckpointPolicy:
    """Wrap an OpenPI checkpoint behind the connector rollout policy API.

    Real images are required by default. Zero images require explicit opt-in
    and are checkpoint API debugging only.
    """

    def __init__(
        self,
        config_name: str,
        checkpoint_path: str | pathlib.Path,
        *,
        use_dummy_images: bool = False,
        debug: bool = True,
        state_adapter: str | None = None,
    ):
        self.config_name = config_name
        self.checkpoint_path = pathlib.Path(checkpoint_path).expanduser().resolve()
        self.use_dummy_images = use_dummy_images
        self.debug = debug
        self.state_adapter = state_adapter or "raw"
        if self.state_adapter != "raw":
            raise ValueError(
                "non-raw state adapters are offline analysis tools and cannot be used for closed-loop insertion "
                "until an inverse action-frame mapping is defined"
            )
        self._policy = None
        self._state_history_len = 1
        self._pending_rng_seed: int | None = None
        self.phase_name = "checkpoint"

    def _load_policy(self):
        if self._policy is not None:
            return
        openpi_config, create_trained_policy = _require_openpi()
        if not (self.checkpoint_path / "params").is_dir():
            raise FileNotFoundError(f"Expected params/ under checkpoint path: {self.checkpoint_path}")
        train_config = openpi_config.get_config(self.config_name)
        self._state_history_len = _expected_state_history_len(train_config)
        self._policy = create_trained_policy(train_config, self.checkpoint_path)
        if self._pending_rng_seed is not None:
            self._policy.reset_rng(self._pending_rng_seed)

    def reset(self, seed: int | None = None) -> None:
        """Reset the optional policy sampling RNG for a new episode."""
        if seed is None:
            return
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("checkpoint policy RNG seed must be an integer")
        if int(seed) < 0:
            raise ValueError("checkpoint policy RNG seed must be non-negative")
        self._pending_rng_seed = int(seed)
        if self._policy is not None:
            self._policy.reset_rng(self._pending_rng_seed)

    def act(self, forcevla_obs: dict[str, Any]) -> np.ndarray:
        self._load_policy()
        policy_in = forcevla_obs_to_policy_input(
            forcevla_obs,
            use_dummy_images=self.use_dummy_images,
            state_history_len=self._state_history_len,
        )
        if self.debug:
            print("[CheckpointPolicy] input keys:", sorted(policy_in.keys()))
            print("[CheckpointPolicy] state shape:", policy_in["state"].shape)
            print("[CheckpointPolicy] expected state history:", self._state_history_len)
            if self.use_dummy_images:
                print(
                    "[CheckpointPolicy] image shape (DUMMY):",
                    policy_in["image"].shape,
                    policy_in["image"].dtype,
                )
                print(
                    "[CheckpointPolicy] wrist_image shape (DUMMY):",
                    policy_in["wrist_image"].shape,
                    policy_in["wrist_image"].dtype,
                )
            else:
                img = policy_in["image"]
                wr = policy_in["wrist_image"]
                print(
                    "[CheckpointPolicy] image shape (REAL):",
                    img.shape,
                    img.dtype,
                    f"nonzero={np.count_nonzero(img)}/{img.size}",
                )
                print(
                    "[CheckpointPolicy] wrist_image shape (REAL):",
                    wr.shape,
                    wr.dtype,
                    f"nonzero={np.count_nonzero(wr)}/{wr.size}",
                )

        outputs = self._policy.infer(policy_in)

        if self.debug:
            print("[CheckpointPolicy] output keys:", sorted(outputs.keys()))
            if "actions" in outputs:
                print("[CheckpointPolicy] raw actions shape:", np.asarray(outputs["actions"]).shape)

        first = extract_first_action(outputs["actions"])
        action = action_from_policy_output(first)
        if self.debug:
            print("[CheckpointPolicy] final action shape:", action.shape)
        return action
