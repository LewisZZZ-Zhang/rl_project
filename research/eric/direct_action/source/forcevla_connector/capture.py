"""Render reproducible connector-insertion frames from task and wrist cameras."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from forcevla_connector.environment import make_connector_env
from forcevla_connector.environment import set_connector_osc_gains
from forcevla_connector.evaluation import FREE_SPACE_DAMPING
from forcevla_connector.evaluation import FREE_SPACE_KP
from forcevla_connector.evaluation import ControllerSettings
from forcevla_connector.evaluation import _current_eef_rotation
from forcevla_connector.evaluation import _pose_reached
from forcevla_connector.evaluation import _step_to_pose
from forcevla_connector.evaluation import _target_eef_pose
from forcevla_connector.protocol import CONTRACT_ID
from forcevla_connector.spec import FixturePose

CAMERAS = ("insertion_front", "insertion_side", "robot0_eye_in_hand")


def _save_observation_images(obs: dict, output_dir: Path, stage: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for camera in CAMERAS:
        image = np.flipud(np.asarray(obs[f"{camera}_image"], dtype=np.uint8))
        Image.fromarray(image).save(output_dir / f"{stage}_{camera}.png")


def _drive_until_reached(
    env,
    obs,
    target_position,
    target_rotation,
    settings,
    max_steps,
):
    dwell = 0
    for _ in range(max_steps):
        obs, _action, done = _step_to_pose(
            env,
            obs,
            target_position,
            target_rotation,
            settings,
        )
        dwell = dwell + 1 if _pose_reached(obs, target_position, target_rotation, settings) else 0
        if dwell >= settings.transition_dwell or done:
            break
    return obs


def capture(output_dir: Path, seed: int = 0) -> dict:
    settings = ControllerSettings()
    fixture = FixturePose()
    env = make_connector_env(
        fixture_pose=fixture,
        seed=seed,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=list(CAMERAS),
        horizon=850,
    )
    try:
        obs = env.reset()
        _save_observation_images(obs, output_dir, "00_reset")
        _tip, _plug_position, plug_rotation = env.plug_pose()
        eef_to_plug_rotation = _current_eef_rotation(obs).T @ plug_rotation
        set_connector_osc_gains(env, FREE_SPACE_KP, FREE_SPACE_DAMPING)

        approach_position, target_rotation = _target_eef_pose(
            fixture,
            -settings.approach_height,
            np.zeros(2),
            eef_to_plug_rotation,
        )
        obs = _drive_until_reached(
            env,
            obs,
            approach_position,
            target_rotation,
            settings,
            settings.approach_timeout + 100,
        )
        _save_observation_images(obs, output_dir, "01_approach")

        inserted_position, target_rotation = _target_eef_pose(
            fixture,
            settings.final_depth,
            np.zeros(2),
            eef_to_plug_rotation,
        )
        obs = _drive_until_reached(
            env,
            obs,
            inserted_position,
            target_rotation,
            settings,
            settings.insert_timeout,
        )
        for _ in range(env.connector_spec.success_dwell_steps):
            obs, _action, _done = _step_to_pose(
                env,
                obs,
                inserted_position,
                target_rotation,
                settings,
            )
        _save_observation_images(obs, output_dir, "02_inserted")
        metrics = env.insertion_metrics().to_dict()
        if not metrics["task_success"]:
            raise RuntimeError(f"Capture rollout did not achieve insertion: {metrics}")
        metadata = {
            "contract_id": CONTRACT_ID,
            "seed": seed,
            "cameras": list(CAMERAS),
            "image_shape": [480, 640, 3],
            "final_metrics": metrics,
        }
        (output_dir / "capture_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return metadata
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/images/connector_insertion"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(capture(args.output_dir, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
