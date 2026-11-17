"""Fixed-budget PPO for the proprioception-to-vision task ladder."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization

from rl_project.ladder_env import LadderEnv, TASKS
from rl_project.paths import ROOT, implementation_fingerprint
from rl_project.train import EvaluationCallback


def fingerprint():
    result = implementation_fingerprint()
    result["extension_sha256"] = {
        name: hashlib.sha256((ROOT / "src/rl_project" / name).read_bytes()).hexdigest()
        for name in ("proprio.py", "ladder_env.py", "ladder_train.py")}
    return result


def make_env(task, split, horizon, vision=False, monitor_path=None):
    return Monitor(LadderEnv(task, split, horizon, vision), filename=monitor_path,
                   info_keywords=("is_success", "goal_gap"))


class LadderEvaluation(EvaluationCallback):
    """Final checkpoint is primary; metrics retain task-specific physical units."""

    def __init__(self, env, output, interval):
        super().__init__(env, output, interval, 10)
        self.log_file.close()
        self.log_file = (output / "validation.csv").open("w", newline="")
        self.writer = csv.DictWriter(self.log_file, fieldnames=[
            "evaluation", "step", "episode", "return", "success", "goal_gap",
            "goal_gap_unit", "initial_state_id"])
        self.writer.writeheader()

    def _evaluate_policy(self):
        sync_envs_normalization(self.training_env, self.eval_env)
        successes = []
        for episode, state_id in enumerate(self.eval_env.get_attr("state_ids")[0]):
            self.eval_env.seed(10000 + episode)
            self.eval_env.set_options({"initial_state_id": state_id})
            obs, total = self.eval_env.reset(), 0.0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = self.eval_env.step(action)
                total += float(rewards[0])
                if dones[0]:
                    info = infos[0]
                    successes.append(float(info["is_success"]))
                    self.writer.writerow({"evaluation": self.evaluation, "step": self.num_timesteps,
                        "episode": episode, "return": total, "success": successes[-1],
                        **{key: info[key] for key in ("goal_gap", "goal_gap_unit", "initial_state_id")}})
                    break
        self.log_file.flush()
        self.evaluation += 1
        success = float(np.mean(successes))
        self.logger.record("validation/success_rate", success)
        self.model.save(self.output / "latest_model")
        self.training_env.save(self.output / "latest_vecnormalize.pkl")
        print(f"VALIDATION step={self.num_timesteps} success={success:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    required = {"phase": "exploratory", "reward": "original_sparse", "observation_dim": 8,
                "eval_state_ids": list(range(30, 40))}
    if (any(config.get(k) != v for k, v in required.items()) or config["task"] not in TASKS
            or config["observation_mode"] not in ("proprio8", "proprio8_rgb")
            or args.seed not in config["seeds"] or config["fingerprint"] != fingerprint()):
        parser.error("Run differs from frozen protocol/source/runtime")
    if config["steps"] <= 0 or config["steps"] % (256 * config["envs"]):
        parser.error("Budget must contain complete rollouts")
    vision = config["observation_mode"] == "proprio8_rgb"
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; refusing silent CPU fallback")
    policy_kwargs = {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}
    if vision:
        policy_kwargs["features_extractor_kwargs"] = {"cnn_output_dim": 128}
    parameters = dict(learning_rate=config["learning_rate"], n_steps=256, batch_size=256,
        n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=policy_kwargs,
        seed=args.seed, device=config["device"])
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"config": config, "config_sha256": hashlib.sha256(content).hexdigest(),
        "seed": args.seed, "ppo": parameters, "fingerprint": fingerprint(),
        "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "project_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "reward": "original_sparse", "observation_dim": 8, "observation_mode": config["observation_mode"],
        "environment_protocol": "v2", "test_evaluated": False, "checkpoint_selection": "fixed-budget final",
        "image_shape": [3, 84, 84] if vision else None,
        "visual_encoder": "two scratch NatureCNNs, 128 features each" if vision else None}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train_env = eval_env = callback = None
    try:
        raw = SubprocVecEnv([partial(make_env, config["task"], "train", config["horizon"], vision,
            str(args.output / f"train_{i}")) for i in range(config["envs"])], start_method="spawn")
        norm = {"norm_obs_keys": ["state"]} if vision else {}
        train_env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10, **norm)
        eval_env = VecNormalize(DummyVecEnv([partial(make_env, config["task"], "validation",
            config["horizon"], vision)]), training=False, norm_reward=False, **norm)
        model = PPO("MultiInputPolicy" if vision else "MlpPolicy", train_env, verbose=1, **parameters)
        if vision:
            assert model.observation_space["state"].shape == (8,)
        else:
            assert model.observation_space.shape == (8,)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = LadderEvaluation(eval_env, args.output, config["eval_every"])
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
