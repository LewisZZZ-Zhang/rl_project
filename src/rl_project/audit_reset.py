"""Check cold and repeated resets using a trained deterministic policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.env import DrawerEnv


def main():
    """Require identical full trajectories after consecutive seeded resets."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    if not (args.run / "complete.json").exists():
        raise RuntimeError("Audit a completed checkpoint")
    torch.set_num_threads(1)
    env = DrawerEnv(split="validation", horizon=manifest["args"]["horizon"],
                    protocol=manifest.get("environment_protocol", "v1"))
    stats = VecNormalize.load(args.run / "final_vecnormalize.pkl", DummyVecEnv([lambda: env]))
    stats.training = False
    model_path = args.run / "final_model.zip"
    model = PPO.load(model_path, device="cpu")
    results = []
    try:
        for state_id in (30, 31, 32):
            traces = []
            for _ in range(3):
                obs, _ = env.reset(seed=10000 + state_id - 30, options={"initial_state_id": state_id})
                trace = [obs.copy()]
                for _ in range(env.horizon):
                    action, _ = model.predict(stats.normalize_obs(obs[None])[0], deterministic=True)
                    obs, _, terminated, truncated, _ = env.step(action)
                    trace.append(obs.copy())
                    if terminated or truncated:
                        break
                traces.append(np.asarray(trace))
            for trace in traces[1:]:
                np.testing.assert_array_equal(traces[0], trace)
            results.append({"state_id": state_id, "repetitions": 3,
                            "steps_per_episode": len(traces[0]) - 1,
                            "maximum_observation_difference": 0.0})
        report = {"run": str(args.run), "protocol": env.protocol,
                  "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  "result": "identical", "cases": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        stats.close()


if __name__ == "__main__":
    main()
