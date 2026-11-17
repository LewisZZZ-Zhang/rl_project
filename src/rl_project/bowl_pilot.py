"""Run a fixed-budget exploratory PPO pilot on sparse bowl placement."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization

from rl_project.bowl_env import BowlEnv, TASK
from rl_project.paths import ROOT, implementation_fingerprint
from rl_project.proprio import ProprioObservation

METRICS = ("bowl_target_distance", "max_bowl_lift", "ever_grasped", "min_bowl_target_distance")


def fingerprint():
    """Record inherited frozen code and task-specific executable source hashes."""
    result = implementation_fingerprint()
    result["extension_sha256"] = {
        name: hashlib.sha256((ROOT / "src/rl_project" / name).read_bytes()).hexdigest()
        for name in ("bowl_env.py", "bowl_pilot.py", "proprio.py")}
    return result


def make_env(split, horizon, monitor_path=None, observation_mode="proprio8"):
    """Construct each simulator in its worker and log episode diagnostics."""
    if observation_mode not in ("proprio8", "privileged87"):
        raise ValueError("Unknown observation mode")
    env = BowlEnv(split=split, horizon=horizon)
    if observation_mode == "proprio8":
        env = ProprioObservation(env)
    return Monitor(env, filename=monitor_path,
                   info_keywords=("is_success", *METRICS))


class ValidationCallback(BaseCallback):
    """Evaluate all ten validation states without using test states or selecting models."""

    def __init__(self, env, output, interval):
        """Open an episode-level log with task-appropriate progress metrics."""
        super().__init__()
        self.eval_env, self.output, self.interval = env, output, interval
        self.next_eval, self.evaluation = interval, 0
        self.handle = (output / "validation.csv").open("w", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=[
            "evaluation", "step", "initial_state_id", "return", "success", "length", *METRICS])
        self.writer.writeheader()

    def evaluate(self):
        """Preserve NumPy training RNG and evaluate with frozen normalization."""
        rng = np.random.get_state()
        try:
            sync_envs_normalization(self.training_env, self.eval_env)
            successes = []
            for state_id in range(30, 40):
                self.eval_env.seed(10000 + state_id)
                self.eval_env.set_options({"initial_state_id": state_id})
                obs = self.eval_env.reset()
                total, length = 0.0, 0
                while True:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, rewards, dones, infos = self.eval_env.step(action)
                    total += float(rewards[0])
                    length += 1
                    if dones[0]:
                        info = infos[0]
                        success = int(info["is_success"])
                        assert total == success, "Sparse reward and success mismatch"
                        successes.append(success)
                        self.writer.writerow({"evaluation": self.evaluation, "step": self.num_timesteps,
                                              "initial_state_id": info["initial_state_id"], "return": total,
                                              "success": success, "length": length,
                                              **{key: info[key] for key in METRICS}})
                        break
            self.handle.flush()
            self.evaluation += 1
            print(f"VALIDATION step={self.num_timesteps} success={np.mean(successes):.3f}", flush=True)
        finally:
            np.random.set_state(rng)

    def _on_training_start(self):
        """Evaluate the untrained policy."""
        self.evaluate()

    def _on_step(self):
        """Record intermediate checkpoints at the preregistered interval."""
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
            self.next_eval += self.interval
        return True

    def _on_training_end(self):
        """Evaluate after the final optimization, distinct from its pre-update callback."""
        self.evaluate()
        self.logger.dump(self.num_timesteps)


def main():
    """Run a fresh approved seed with fixed PPO settings and source snapshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bowl-proprio-pilot.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    if args.seed not in config["seeds"] or config["task"] != TASK or config["phase"] != "exploratory":
        parser.error("Seed/task/phase does not match the pilot plan")
    mode = config["observation_mode"]
    dimensions = {"proprio8": 8, "privileged87": 87}
    if mode not in dimensions or config["observation_dim"] != dimensions[mode]:
        parser.error("Observation mode and dimension disagree")
    if config["eval_state_ids"] != list(range(30, 40)) or config["reward"] != "original_sparse":
        parser.error("Pilot requires all ten validation states and original sparse reward")
    actual = fingerprint()
    if actual != config["fingerprint"]:
        parser.error("Code or dependency fingerprint differs from the pilot plan")
    if config["steps"] % (config["envs"] * 256):
        parser.error("Budget must contain complete PPO rollouts")
    args.output.mkdir(parents=True, exist_ok=False)
    parameters = dict(learning_rate=config["learning_rate"], n_steps=256, batch_size=256,
                      n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                      ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                      policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
                      seed=args.seed, device="cpu")
    manifest = {"config": config, "config_sha256": hashlib.sha256(content).hexdigest(),
                "seed": args.seed, "ppo": parameters, "fingerprint": actual,
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "project_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "reward": "original_sparse", "observation_dim": dimensions[mode],
                "observation_mode": mode, "test_evaluated": False}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train_env = eval_env = callback = None
    try:
        raw = SubprocVecEnv([partial(make_env, "train", config["horizon"],
                                    str(args.output / f"train_{i}"), mode) for i in range(config["envs"])],
                           start_method="spawn")
        train_env = VecNormalize(raw, norm_obs=True, norm_reward=False, clip_obs=10)
        eval_env = VecNormalize(DummyVecEnv([partial(make_env, "validation", config["horizon"], observation_mode=mode)]),
                                training=False, norm_reward=False)
        model = PPO("MlpPolicy", train_env, verbose=1, **parameters)
        assert model.observation_space.shape == (dimensions[mode],)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = ValidationCallback(eval_env, args.output, config["eval_every"])
        model.learn(total_timesteps=config["steps"], callback=callback)
        model.save(args.output / "final_model")
        train_env.save(args.output / "final_vecnormalize.pkl")
        (args.output / "complete.json").write_text(json.dumps({"timesteps": model.num_timesteps}))
    finally:
        if callback is not None:
            callback.handle.close()
        for env in (train_env, eval_env):
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()
