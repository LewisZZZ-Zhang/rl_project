"""Record fixed validation episodes and videos from a saved PPO checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.env import DrawerEnv
from rl_project.paths import ROOT, TASK
from rl_project.proprio import ProprioObservation


def main():
    """Evaluate specified validation states with frozen normalization and policy."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", choices=["final", "best"], default="final")
    parser.add_argument("--state-ids", type=int, nargs="+", default=[30, 31, 32])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if not (args.run / "complete.json").exists():
        raise RuntimeError("Evaluate completed runs to avoid partially written checkpoints")
    manifest = json.loads((args.run / "manifest.json").read_text())
    robot_only = manifest.get("observation_mode") == "proprio8"
    if robot_only:
        from rl_project.drawer_proprio import fingerprint
        if manifest["config"]["task"] != TASK or manifest["fingerprint"] != fingerprint():
            raise ValueError("Robot-only replay requires the matching drawer task and runtime")
        libero_commit = manifest["fingerprint"]["libero_commit"]
        horizon = manifest["config"]["horizon"]
    else:
        libero_commit = manifest["libero_commit"]
        horizon = manifest["args"]["horizon"]
    if libero_commit != (ROOT / "third_party/libero-revision.txt").read_text().strip():
        raise ValueError("Checkpoint LIBERO version differs from installed source")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    raw = DrawerEnv(split="validation", horizon=horizon,
                    render_mode="rgb_array" if args.video else None,
                    protocol=manifest.get("environment_protocol", "v1"))
    if robot_only:
        raw = ProprioObservation(raw)
    normalizer = VecNormalize.load(args.run / f"{args.checkpoint}_vecnormalize.pkl", DummyVecEnv([lambda: raw]))
    normalizer.training = False
    normalizer.norm_reward = False
    model_path = args.run / f"{args.checkpoint}_model.zip"
    model = PPO.load(model_path, device="cpu")
    if robot_only:
        assert model.observation_space.shape == (8,) and normalizer.obs_rms.mean.shape == (8,)
    results = []
    try:
        for state_id in args.state_ids:
            obs, initial = raw.reset(seed=10000 + state_id - 30, options={"initial_state_id": state_id})
            trajectory = []
            total = 0.0
            writer = None
            try:
                if args.video:
                    writer = imageio.get_writer(args.output / f"state_{state_id}.mp4", fps=10)
                    frame = raw.render()
                    imageio.imwrite(args.output / f"state_{state_id}_initial.png", frame)
                    writer.append_data(frame)
                for step in range(horizon):
                    normalized = normalizer.normalize_obs(obs[None])[0]
                    action, _ = model.predict(normalized, deterministic=True)
                    obs, reward, terminated, truncated, info = raw.step(action)
                    if not np.isfinite(obs).all():
                        raise RuntimeError("Non-finite simulator observation")
                    total += reward
                    trajectory.append({"step": step + 1, "action": action.tolist(), "reward": reward, **info})
                    if writer and ((step + 1) % 2 == 0 or terminated or truncated):
                        writer.append_data(raw.render())
                    if terminated or truncated:
                        break
                if args.video:
                    imageio.imwrite(args.output / f"state_{state_id}_final.png", raw.render())
            finally:
                if writer:
                    writer.close()
            (args.output / f"state_{state_id}_trajectory.json").write_text(json.dumps(trajectory, indent=2))
            results.append({"state_id": state_id, "length": len(trajectory), "return": total,
                            "initial_drawer_qpos": initial["drawer_qpos"], **info})
            print(results[-1], flush=True)
        report = {"scope": "Selected validation episodes, not an unbiased test estimate",
                  "run": str(args.run), "checkpoint": args.checkpoint,
                  "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  "observation_mode": manifest.get("observation_mode", "privileged"),
                  "policy": "deterministic", "episodes": results}
        (args.output / "evaluation.json").write_text(json.dumps(report, indent=2))
    finally:
        normalizer.close()


if __name__ == "__main__":
    main()
