"""Replay the preselected first pilot seed on fixed validation states."""

import argparse
import hashlib
import json
from pathlib import Path

from rl_project.bowl_env import BowlEnv
from rl_project.bowl_pilot import fingerprint
from rl_project.proprio import ProprioObservation
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def main():
    """Save complete episodes; rendering is for review and never a policy input."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    complete = json.loads((args.run / "complete.json").read_text())
    config = manifest["config"]
    if (manifest["seed"] != config["seeds"][0] or manifest["observation_mode"] != "proprio8"
            or complete["timesteps"] != config["steps"] or manifest["fingerprint"] != fingerprint()):
        raise ValueError("Require completed first seed, 8D observations and matching runtime")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env = ProprioObservation(BowlEnv(split="validation", horizon=config["horizon"], render_mode="rgb_array"))
    normalizer = VecNormalize.load(args.run / "final_vecnormalize.pkl", DummyVecEnv([lambda: env]))
    normalizer.training, normalizer.norm_reward = False, False
    model_path = args.run / "final_model.zip"
    model = PPO.load(model_path, device="cpu")
    assert model.observation_space.shape == (8,) and normalizer.obs_rms.mean.shape == (8,)
    episodes = []
    try:
        for state_id in (30, 31, 32):
            obs, initial = env.reset(seed=10000 + state_id, options={"initial_state_id": state_id})
            trajectory, total = [], 0.0
            with imageio.get_writer(args.output / f"state_{state_id}.mp4", fps=10) as writer:
                imageio.imwrite(args.output / f"state_{state_id}_initial.png", env.render())
                writer.append_data(env.render())
                for step in range(config["horizon"]):
                    assert obs.shape == (8,) and np.isfinite(obs).all()
                    action, _ = model.predict(normalizer.normalize_obs(obs[None]), deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action[0])
                    total += reward
                    trajectory.append({"step": step + 1, "action": action[0].tolist(),
                                       "policy_observation": obs.tolist(), "reward": reward, **info})
                    if (step + 1) % 2 == 0 or terminated or truncated:
                        writer.append_data(env.render())
                    if terminated or truncated:
                        break
                imageio.imwrite(args.output / f"state_{state_id}_final.png", env.render())
            (args.output / f"state_{state_id}_trajectory.json").write_text(json.dumps(trajectory, indent=2))
            episodes.append({"length": len(trajectory), "return": total, **info})
        report = {"scope": "First seed and fixed validation states 30,31,32; not test results",
                  "seed": manifest["seed"], "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  "policy_input": "8D robot-only; rendered images never passed to model", "episodes": episodes}
        (args.output / "evaluation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        normalizer.close()


if __name__ == "__main__":
    main()
