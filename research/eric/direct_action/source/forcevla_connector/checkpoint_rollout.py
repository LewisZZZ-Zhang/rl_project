"""Run a learned ForceVLA/OpenPI checkpoint in connector insertion.

The maintained checkpoint contract predicts an absolute XYZ/RPY target. This
runner explicitly converts it to the delta pose expected by robosuite OSC;
directly sending the absolute vector as an OSC delta is invalid.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

from forcevla_connector.action_adapter import absolute_rpy_action_to_osc_delta
from forcevla_connector.camera_adapter import DEFAULT_WRENCH_HISTORY_LENGTH
from forcevla_connector.camera_adapter import MAIN_CAMERA_NAME
from forcevla_connector.camera_adapter import extract_checkpoint_observation
from forcevla_connector.camera_adapter import image_nonzero_fraction
from forcevla_connector.camera_adapter import make_camera_env
from forcevla_connector.checkpoint_policy import CheckpointPolicy
from forcevla_connector.environment import OSC_ROTATION_OUTPUT_LIMIT
from forcevla_connector.environment import OSC_TRANSLATION_OUTPUT_LIMIT
from forcevla_connector.environment import make_connector_env
from forcevla_connector.policy_bridge import WrenchHistoryBuffer

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPOSITORY_ROOT / "local_checkpoints" / "forcevla_lora_baseline_249"


def _limit_vector_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= limit or norm < 1e-12:
        return vector.copy()
    return vector * (limit / norm)


def normalize_osc_delta_action(
    physical_delta_action: np.ndarray,
    *,
    max_translation_step_m: float = 0.002,
    max_rotation_step_rad: float = math.radians(1.5),
    controller_translation_limit_m: float = OSC_TRANSLATION_OUTPUT_LIMIT,
    controller_rotation_limit_rad: float = OSC_ROTATION_OUTPUT_LIMIT,
) -> np.ndarray:
    """Limit physical deltas, then normalize them for robosuite OSC input."""
    action = np.asarray(physical_delta_action, dtype=np.float32).reshape(7)
    limits = np.asarray(
        (
            max_translation_step_m,
            max_rotation_step_rad,
            controller_translation_limit_m,
            controller_rotation_limit_rad,
        ),
        dtype=np.float64,
    )
    if not np.isfinite(action).all():
        raise ValueError("physical_delta_action must contain only finite values")
    if not np.isfinite(limits).all() or np.any(limits <= 0.0):
        raise ValueError("OSC step and controller limits must be finite and positive")
    normalized = np.empty(7, dtype=np.float32)
    translation = _limit_vector_norm(action[:3], max_translation_step_m)
    rotation = _limit_vector_norm(action[3:6], max_rotation_step_rad)
    normalized[:3] = translation / controller_translation_limit_m
    normalized[3:6] = rotation / controller_rotation_limit_rad
    normalized[6] = np.clip(action[6], -1.0, 1.0)
    return np.clip(normalized, -1.0, 1.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="forcevla_lora")
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max-steps", type=int, default=700)
    parser.add_argument("--history-length", type=int, default=DEFAULT_WRENCH_HISTORY_LENGTH)
    parser.add_argument("--tare-steps", type=int, default=20)
    parser.add_argument("--use-dummy-images", action="store_true", help="checkpoint API debugging only")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-translation-step-m", type=float, default=0.002)
    parser.add_argument("--max-rotation-step-deg", type=float, default=1.5)
    parser.add_argument("--force-limit-n", type=float, default=20.0)
    parser.add_argument("--torque-limit-nm", type=float, default=1.0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument(
        "--video-path",
        type=Path,
        default=REPOSITORY_ROOT / "forcevla_connector" / "videos" / "checkpoint_rollout.mp4",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    checkpoint = args.checkpoint_path.expanduser().resolve()
    if not (checkpoint / "params").is_dir():
        print(f"ERROR: missing checkpoint params at {checkpoint / 'params'}", file=sys.stderr)
        return 2
    positive_values = {
        "history-length": args.history_length,
        "tare-steps": args.tare_steps,
        "max-steps": args.max_steps,
        "max-translation-step-m": args.max_translation_step_m,
        "max-rotation-step-deg": args.max_rotation_step_deg,
        "force-limit-n": args.force_limit_n,
        "torque-limit-nm": args.torque_limit_nm,
    }
    if any(not np.isfinite(value) or value <= 0 for value in positive_values.values()):
        print(f"ERROR: these options must be finite and positive: {positive_values}", file=sys.stderr)
        return 2

    horizon = args.tare_steps + args.max_steps + 1
    env = make_connector_env(horizon=horizon) if args.use_dummy_images else make_camera_env(horizon=horizon)
    video_frames: list[np.ndarray] = []
    try:
        observation = env.reset()
        hold_action = np.zeros(7, dtype=np.float32)
        hold_action[6] = -1.0
        tare_samples: list[np.ndarray] = []
        for tare_index in range(args.tare_steps):
            observation, _reward, done, _info = env.step(hold_action)
            if tare_index >= args.tare_steps // 2:
                tare_samples.append(env.wrench_sensor_local().copy())
            if done:
                raise RuntimeError("environment ended during wrench tare")
        wrench_bias = np.mean(tare_samples, axis=0)
        history = WrenchHistoryBuffer(
            args.history_length,
            pad_interval_s=1.0 / 20.0,
        )
        policy = CheckpointPolicy(
            config_name=args.config_name,
            checkpoint_path=checkpoint,
            use_dummy_images=args.use_dummy_images,
            debug=False,
        )
        policy.reset()
        if args.use_dummy_images:
            print("=== DUMMY IMAGES: API DEBUG ONLY; evaluation_valid=false ===")

        success = False
        success_dwell = 0
        termination_reason = "horizon"
        for step in range(args.max_steps):
            checkpoint_observation = extract_checkpoint_observation(
                env,
                observation,
                history,
                wrench_bias_local=wrench_bias,
                use_dummy_images=args.use_dummy_images,
            )
            absolute_action = policy.act(checkpoint_observation)
            state = np.asarray(checkpoint_observation["state"], dtype=np.float32)
            osc_action = absolute_rpy_action_to_osc_delta(
                state[:3],
                state[3:6],
                absolute_action,
            )
            osc_action = normalize_osc_delta_action(
                osc_action,
                max_translation_step_m=args.max_translation_step_m,
                max_rotation_step_rad=math.radians(args.max_rotation_step_deg),
            )
            observation, _reward, done, _info = env.step(osc_action)

            wrench_trace = env.last_step_wrench_samples_local()
            if wrench_trace.size == 0:
                wrench_trace = env.wrench_sensor_local()[None, :]
            tared_trace = wrench_trace - wrench_bias[None, :]
            force_norm = float(np.max(np.linalg.norm(tared_trace[:, :3], axis=1)))
            torque_norm = float(np.max(np.linalg.norm(tared_trace[:, 3:], axis=1)))
            metrics = env.insertion_metrics()
            if args.save_video and not args.use_dummy_images:
                video_frames.append(checkpoint_observation["image"].copy())
            if step % max(args.log_every, 1) == 0:
                print(
                    f"step={step:04d} depth={1000.0 * metrics.depth:6.2f}mm "
                    f"lateral={1000.0 * metrics.lateral_norm:5.2f}mm "
                    f"force={force_norm:5.2f}N torque={torque_norm:5.3f}Nm "
                    f"image_nonzero={image_nonzero_fraction(checkpoint_observation['image']):.3f}"
                )

            success_dwell = success_dwell + 1 if metrics.task_success else 0
            if success_dwell >= env.connector_spec.success_dwell_steps:
                success = True
                termination_reason = "task_success"
                break
            if force_norm > args.force_limit_n or torque_norm > args.torque_limit_nm:
                termination_reason = "wrench_limit"
                break
            if env.has_forbidden_contact():
                termination_reason = "forbidden_contact"
                break
            if done:
                termination_reason = "environment_done"
                break

        if args.save_video and video_frames:
            args.video_path.parent.mkdir(parents=True, exist_ok=True)
            import imageio.v2 as imageio  # noqa: PLC0415

            imageio.mimsave(args.video_path, video_frames, fps=20)
            print(f"saved video: {args.video_path}")

        final_metrics = env.insertion_metrics()
        if args.use_dummy_images:
            print(
                "evaluation_valid=false image_source=dummy "
                f"task_success_unscored={success} reason={termination_reason} "
                f"final_depth={1000.0 * final_metrics.depth:.2f}mm"
            )
            return 0
        print(
            f"evaluation_valid=true image_source={MAIN_CAMERA_NAME} success={success} "
            f"reason={termination_reason} final_depth={1000.0 * final_metrics.depth:.2f}mm"
        )
        return 0 if success else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
