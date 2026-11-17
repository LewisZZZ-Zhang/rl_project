"""Train the simple drawer-closing task using only eight robot state inputs."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.env import DrawerEnv
from rl_project.paths import ROOT, TASK, implementation_fingerprint
from rl_project.proprio import ProprioObservation
from rl_project.train import EvaluationCallback


def fingerprint():
    """Identify the unchanged drawer runtime plus the robot-only adapter and entry point."""
    result = implementation_fingerprint()
    result["extension_sha256"] = {
        name: hashlib.sha256((ROOT / "src/rl_project" / name).read_bytes()).hexdigest()
        for name in ("proprio.py", "drawer_proprio.py")}
    return result


def make_env(split, horizon, monitor_path=None):
    """Expose the same eight robot sensors to actor and critic; log closure separately."""
    if split not in ("train", "validation"):
        raise ValueError("This exploratory protocol excludes test evaluation")
    env = ProprioObservation(DrawerEnv(split=split, horizon=horizon, protocol="v2"))
    return Monitor(env, filename=monitor_path, info_keywords=("is_success", "closure_distance"))


def main():
    """Train a fresh fixed-budget seed with reproducible source and parameter records."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/drawer-proprio-pilot.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    required = {"phase": "exploratory", "task": TASK, "observation_mode": "proprio8",
                "observation_dim": 8, "reward": "original_sparse", "eval_state_ids": list(range(30, 40))}
    if any(config.get(key) != value for key, value in required.items()) or args.seed not in config["seeds"]:
        parser.error("Run does not match the robot-only drawer protocol")
    actual = fingerprint()
    if config["fingerprint"] != actual:
        parser.error("Runtime source or dependencies differ from the pilot plan")
    if config["steps"] <= 0 or config["steps"] % (256 * config["envs"]):
        parser.error("Budget must contain complete rollouts")
    parameters = dict(learning_rate=config["learning_rate"], n_steps=256, batch_size=256,
                      n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                      ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                      policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
                      seed=args.seed, device="cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"config": config, "config_sha256": hashlib.sha256(content).hexdigest(),
                "seed": args.seed, "ppo": parameters, "fingerprint": actual,
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "project_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "reward": "original_sparse", "observation_dim": 8, "observation_mode": "proprio8",
                "environment_protocol": "v2", "test_evaluated": False,
                "checkpoint_selection": "fixed-budget final; validation best saved only as diagnostic"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train_env = eval_env = callback = None
    try:
        raw = SubprocVecEnv([partial(make_env, "train", config["horizon"],
                                    str(args.output / f"train_{i}")) for i in range(config["envs"])],
                           start_method="spawn")
        train_env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10)
        eval_env = VecNormalize(DummyVecEnv([partial(make_env, "validation", config["horizon"])]),
                                training=False, norm_reward=False)
        model = PPO("MlpPolicy", train_env, verbose=1, **parameters)
        assert model.observation_space.shape == (8,)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = EvaluationCallback(eval_env, args.output, config["eval_every"], 10)
        model.learn(total_timesteps=config["steps"], callback=callback)
        model.save(args.output / "final_model")
        train_env.save(args.output / "final_vecnormalize.pkl")
        (args.output / "complete.json").write_text(json.dumps({"timesteps": model.num_timesteps}))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train_env, eval_env):
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()
