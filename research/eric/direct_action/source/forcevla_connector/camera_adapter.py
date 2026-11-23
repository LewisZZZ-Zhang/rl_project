"""Camera and policy-observation adapter for connector insertion.

Only whitelisted policy fields leave this module. Exact socket pose, contact
identities, insertion depth, and success labels stay in the evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from forcevla_connector.environment import ConnectorInsertionEnv
from forcevla_connector.environment import make_connector_env
from forcevla_connector.policy_bridge import WrenchHistoryBuffer
from forcevla_connector.policy_bridge import build_canonical_policy_observation
from forcevla_connector.policy_bridge import canonical_observation_to_checkpoint_input
from forcevla_connector.protocol import LANGUAGE_INSTRUCTION
from forcevla_connector.protocol import POLICY_STATE_SCHEMA

TARGET_IMAGE_HWC = (480, 640, 3)
MAIN_CAMERA_NAME = "insertion_front"
WRIST_CAMERA_NAME = "robot0_eye_in_hand"
POLICY_CAMERA_NAMES = (MAIN_CAMERA_NAME, WRIST_CAMERA_NAME)
DEFAULT_WRENCH_HISTORY_LENGTH = 8


def make_camera_env(
    *,
    camera_names: list[str] | None = None,
    camera_height: int = TARGET_IMAGE_HWC[0],
    camera_width: int = TARGET_IMAGE_HWC[1],
    horizon: int = 700,
    control_freq: int = 20,
) -> ConnectorInsertionEnv:
    """Construct the maintained task with real offscreen camera observations."""
    return make_connector_env(
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=camera_names or list(POLICY_CAMERA_NAMES),
        camera_height=camera_height,
        camera_width=camera_width,
        horizon=horizon,
        control_freq=control_freq,
    )


def list_mujoco_cameras(env: ConnectorInsertionEnv) -> list[str]:
    """Return all named cameras in model order."""
    return [name for index in range(env.sim.model.ncam) if (name := env.sim.model.camera(index).name)]


def robosuite_image_to_uint8_hwc(image: Any) -> np.ndarray:
    """Convert a robosuite image to contiguous, upright uint8 HWC."""
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"camera image must be HxWx3 or 3xHxW, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        array = np.rint(255.0 * np.clip(array, 0.0, 1.0)).astype(np.uint8)
    else:
        array = array.astype(np.uint8, copy=False)
    # robosuite can expose an already flipped, negative-stride view into the
    # renderer's reusable pixel buffer. Flipping that view again may produce a
    # contiguous array that still aliases the renderer. The next camera render
    # then overwrites the previous camera image. Force ownership here so every
    # control sample keeps two independent, stable frames.
    return np.array(np.flipud(array), dtype=np.uint8, order="C", copy=True)


def ensure_image_shape(
    image: np.ndarray,
    target_hw: tuple[int, int] = TARGET_IMAGE_HWC[:2],
) -> np.ndarray:
    """Resize one RGB frame only when its shape differs from the policy input."""
    height, width = target_hw
    if image.shape == (height, width, 3):
        return np.ascontiguousarray(image, dtype=np.uint8)
    from PIL import Image  # noqa: PLC0415

    resized = Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    return np.ascontiguousarray(resized, dtype=np.uint8)


def extract_camera_images(
    observation: Mapping[str, Any],
    *,
    main_camera_name: str = MAIN_CAMERA_NAME,
    wrist_camera_name: str = WRIST_CAMERA_NAME,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the two declared policy cameras without privileged fallbacks."""
    keys = (f"{main_camera_name}_image", f"{wrist_camera_name}_image")
    missing = [key for key in keys if key not in observation]
    if missing:
        raise KeyError(f"missing camera observations: {', '.join(missing)}")
    main_image, wrist_image = (ensure_image_shape(robosuite_image_to_uint8_hwc(observation[key])) for key in keys)
    return main_image, wrist_image


def build_policy_state(observation: Mapping[str, Any], wrench_local: Any) -> np.ndarray:
    """Build checkpoint-compatible ``[xyz, rpy, gripper, wrench]`` state."""
    eef_position = np.asarray(observation["robot0_eef_pos"], dtype=np.float32).reshape(-1)
    eef_quaternion_xyzw = np.asarray(observation["robot0_eef_quat_site"], dtype=np.float64).reshape(-1)
    if eef_position.shape != (3,) or eef_quaternion_xyzw.shape != (4,):
        raise ValueError(
            "expected robot0_eef_pos shape (3,) and robot0_eef_quat_site shape (4,), "
            f"got {eef_position.shape} and {eef_quaternion_xyzw.shape}"
        )
    eef_rpy = Rotation.from_quat(eef_quaternion_xyzw).as_euler("xyz").astype(np.float32)

    gripper_qpos = np.asarray(observation["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
    if gripper_qpos.size < 1:
        raise ValueError("robot0_gripper_qpos must contain at least one value")
    state = np.concatenate(
        (
            eef_position,
            eef_rpy,
            gripper_qpos[:1],
            np.asarray(wrench_local, dtype=np.float32).reshape(6),
        )
    )
    return POLICY_STATE_SCHEMA.validate(state).copy()


def extract_canonical_observation(
    env: ConnectorInsertionEnv,
    observation: Mapping[str, Any],
    wrench_history: WrenchHistoryBuffer,
    *,
    wrench_bias_local: Any | None = None,
    use_dummy_images: bool = False,
    main_camera_name: str = MAIN_CAMERA_NAME,
    wrist_camera_name: str = WRIST_CAMERA_NAME,
    language_instruction: str = LANGUAGE_INSTRUCTION,
) -> dict[str, Any]:
    """Sample sensors and return the validated, non-privileged policy contract."""
    wrench = env.wrench_sensor_local().astype(np.float32)
    if wrench_bias_local is not None:
        wrench = wrench - np.asarray(wrench_bias_local, dtype=np.float32).reshape(6)

    timestamp_s = float(env.sim.data.time)
    if not wrench_history.initialized or timestamp_s > wrench_history.newest_timestamp_s:
        wrench_history.append(wrench, timestamp_s=timestamp_s)
    elif timestamp_s < wrench_history.newest_timestamp_s:
        raise ValueError("simulation time moved backwards relative to wrench history")
    history, timestamps = wrench_history.snapshot()

    if use_dummy_images:
        warnings.warn("using zero images for checkpoint API debugging only", stacklevel=2)
        main_image = np.zeros(TARGET_IMAGE_HWC, dtype=np.uint8)
        wrist_image = np.zeros(TARGET_IMAGE_HWC, dtype=np.uint8)
    else:
        main_image, wrist_image = extract_camera_images(
            observation,
            main_camera_name=main_camera_name,
            wrist_camera_name=wrist_camera_name,
        )

    return build_canonical_policy_observation(
        state=build_policy_state(observation, wrench),
        wrench_history=history,
        wrench_timestamps_s=timestamps,
        main_image=main_image,
        wrist_image=wrist_image,
        main_camera_name=main_camera_name,
        wrist_camera_name=wrist_camera_name,
        language_instruction=language_instruction,
        observation_timestamp_s=timestamp_s,
        proprioception_timestamp_s=timestamp_s,
    )


def extract_checkpoint_observation(
    env: ConnectorInsertionEnv,
    observation: Mapping[str, Any],
    wrench_history: WrenchHistoryBuffer,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return only the legacy keys consumed by ``CheckpointPolicy``."""
    main_camera_name = str(kwargs.get("main_camera_name", MAIN_CAMERA_NAME))
    wrist_camera_name = str(kwargs.get("wrist_camera_name", WRIST_CAMERA_NAME))
    canonical = extract_canonical_observation(
        env,
        observation,
        wrench_history,
        **kwargs,
    )
    return canonical_observation_to_checkpoint_input(
        canonical,
        main_camera_name=main_camera_name,
        wrist_camera_name=wrist_camera_name,
    )


def image_nonzero_fraction(image: np.ndarray) -> float:
    """Small render-health diagnostic; not a task observation or success metric."""
    array = np.asarray(image)
    return float(np.count_nonzero(array)) / float(array.size)
