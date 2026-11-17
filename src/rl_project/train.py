"""Reproducible state-input PPO pilots with held-out validation logging."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
from functools import partial
from pathlib import Path

import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization

from rl_project.env import DrawerEnv
from rl_project.paths import ROOT, implementation_fingerprint


def make_env(split, horizon, monitor_path=None, protocol="v2"):
    """Create a monitored environment inside the owning worker process."""
    return Monitor(DrawerEnv(split=split, horizon=horizon, protocol=protocol), filename=monitor_path,
                   info_keywords=("is_success", "closure_distance"))


class EvaluationCallback(BaseCallback):
    """Evaluate a fixed split; test use requires a frozen study specification."""

    def __init__(self, env, output, interval, episodes, split="validation"):
        """Configure validation intervals in total environment transitions."""
        super().__init__()
        self.eval_env = env
        self.output = output
        self.interval = interval
        self.episodes = episodes
        self.split = split
        self.next_eval = interval
        self.best = float("-inf")
        self.evaluation = 0
        self.log_file = (output / f"{split}.csv").open("w", newline="")
        self.writer = csv.DictWriter(self.log_file, fieldnames=["evaluation", "step", "episode", "return", "success", "closure_distance", "initial_state_id"])
        self.writer.writeheader()

    def evaluate(self):
        """Synchronize frozen observation statistics and save all episode metrics."""
        random_state = np.random.get_state()
        try:
            self._evaluate_policy()
        finally:
            np.random.set_state(random_state)

    def _evaluate_policy(self):
        """Execute validation while the caller preserves training RNG state."""
        sync_envs_normalization(self.training_env, self.eval_env)
        state_ids = self.eval_env.get_attr("state_ids")[0]
        successes, returns = [], []
        for episode in range(self.episodes):
            self.eval_env.seed(10000 + episode)
            self.eval_env.set_options({"initial_state_id": state_ids[episode % len(state_ids)]})
            obs = self.eval_env.reset()
            total = 0.0
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = self.eval_env.step(action)
                total += float(rewards[0])
                if dones[0]:
                    info = infos[0]
                    successes.append(float(info["is_success"]))
                    returns.append(total)
                    self.writer.writerow({"evaluation": self.evaluation, "step": self.num_timesteps, "episode": episode,
                                          "return": total, "success": successes[-1],
                                          "closure_distance": info["closure_distance"],
                                          "initial_state_id": info["initial_state_id"]})
                    break
        self.log_file.flush()
        self.evaluation += 1
        success = sum(successes) / len(successes)
        self.logger.record(f"{self.split}/success_rate", success)
        self.logger.record(f"{self.split}/mean_return", sum(returns) / len(returns))
        self.model.save(self.output / "latest_model")
        self.training_env.save(self.output / "latest_vecnormalize.pkl")
        # Final test results must not be used for checkpoint selection.
        if self.split == "validation" and success > self.best:
            self.best = success
            self.model.save(self.output / "best_model")
            self.training_env.save(self.output / "best_vecnormalize.pkl")
        print(f"{self.split.upper()} step={self.num_timesteps} success={success:.3f}", flush=True)

    def _on_training_start(self):
        """Record the starting policy and schedule the next evaluation."""
        self.next_eval = (self.num_timesteps // self.interval + 1) * self.interval
        self.evaluate()

    def _on_step(self):
        """Trigger validation at the configured transition interval."""
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval += self.interval
        return True

    def _on_training_end(self):
        """Capture the final policy and close validation output."""
        self.evaluate()
        self.logger.dump(self.num_timesteps)
        self.log_file.close()


def main():
    """Launch a fresh pilot with explicit parameters and a recorded manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--resume", help="Completed run to continue; --steps is the total target budget")
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v2")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    parser.add_argument("--study-config", help="Frozen confirmatory study JSON, required for test evaluation")
    args = parser.parse_args()
    fingerprint = implementation_fingerprint()
    study = None
    if args.eval_split == "test":
        if not args.study_config or args.resume:
            parser.error("Test curves require a frozen study config and fresh independent training")
        study = json.loads(Path(args.study_config).read_text())
        required = {"protocol": args.protocol, "steps": args.steps, "envs": args.envs,
                    "horizon": args.horizon, "eval_every": args.eval_every, "eval_episodes": args.eval_episodes}
        if study.get("phase") != "confirmatory" or any(study.get(k) != v for k, v in required.items()):
            parser.error("Run settings do not match the frozen confirmatory study")
        if args.seed not in study["seeds"] or args.learning_rate not in [c["learning_rate"] for c in study["configurations"]]:
            parser.error("Seed or learning rate is not in the frozen study")
        if any(study.get(key) != value for key, value in fingerprint.items()):
            parser.error("Runtime source or package versions differ from the frozen study")
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    factories = [partial(make_env, "train", args.horizon, str(output / f"train_{i}"), args.protocol) for i in range(args.envs)]
    raw = SubprocVecEnv(factories, start_method="spawn") if args.envs > 1 else DummyVecEnv(factories)
    parent = Path(args.resume) if args.resume else None
    train_env = (VecNormalize.load(parent / "final_vecnormalize.pkl", raw) if parent
                 else VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10))
    train_env.training = True
    eval_env = VecNormalize(DummyVecEnv([partial(make_env, args.eval_split, args.horizon, protocol=args.protocol)]), training=False, norm_reward=False)
    parameters = dict(learning_rate=args.learning_rate, n_steps=256, batch_size=256,
                      n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                      ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                      policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
                      seed=args.seed, device="cpu")
    manifest = {"args": vars(args), "ppo": parameters, "python": platform.python_version(),
                "libero_commit": (ROOT / "third_party/libero-revision.txt").read_text().strip(),
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "project_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "reward": "original_sparse", "observation": f"qpos_qvel_eef_drawer_{args.protocol}",
                "environment_protocol": args.protocol,
                "success_termination": True, "settling_steps": 5}
    manifest.update(fingerprint)
    if study:
        content = Path(args.study_config).read_bytes()
        manifest["study_sha256"] = hashlib.sha256(content).hexdigest()
        manifest["study"] = study
    if parent:
        parent_manifest = json.loads((parent / "manifest.json").read_text())
        parent_complete = json.loads((parent / "complete.json").read_text())
        if parent_manifest["ppo"] != parameters or parent_manifest["args"]["horizon"] != args.horizon:
            raise ValueError("Resume must preserve PPO hyperparameters and horizon")
        for key in ("libero_commit", "reward", "observation", "success_termination", "settling_steps"):
            if parent_manifest[key] != manifest[key]:
                raise ValueError(f"Resume environment mismatch: {key}")
        if args.steps <= parent_complete["timesteps"]:
            raise ValueError("Resume target must exceed the parent's completed steps")
        manifest["resume"] = {
            "parent": str(parent), "parent_timesteps": parent_complete["timesteps"],
            "checkpoint_sha256": hashlib.sha256((parent / "final_model.zip").read_bytes()).hexdigest(),
            "semantics": "Continue optimizer and normalization; fresh environment resets, not bitwise uninterrupted training",
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    try:
        model = (PPO.load(parent / "final_model.zip", env=train_env, device="cpu") if parent
                 else PPO("MlpPolicy", train_env, verbose=1, **parameters))
        model.set_logger(configure(str(output), ["stdout", "csv"]))
        callback = EvaluationCallback(eval_env, output, args.eval_every, args.eval_episodes, split=args.eval_split)
        model.learn(total_timesteps=args.steps - model.num_timesteps, callback=callback,
                    reset_num_timesteps=parent is None)
        model.save(output / "final_model")
        train_env.save(output / "final_vecnormalize.pkl")
        (output / "complete.json").write_text(json.dumps({"timesteps": model.num_timesteps}))
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
