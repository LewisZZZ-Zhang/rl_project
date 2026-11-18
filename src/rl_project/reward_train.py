"""Matched drawer experiment, with progress feedback during training only."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import LadderEvaluation, fingerprint, make_env
from rl_project.paths import ROOT

REWARD = "drawer_reach_pull_potential_v1"
GAMMA = 0.99


class ProgressReward(gym.Wrapper):
    """Use drawer opening and distance to its moving handle as training signals."""

    def __init__(self, env):
        super().__init__(env)
        if env.task != "open_drawer" or env.split != "train":
            raise ValueError("Shaping requires a drawer training environment")
        model = env.native.sim.model
        mesh = model.mesh_name2id("wooden_cabinet_1_wooden_cabinet_top_handle_vis")
        body = model.body_name2id("wooden_cabinet_1_cabinet_top")
        self.handle, = np.flatnonzero((model.geom_bodyid == body) & (model.geom_dataid == mesh))

    def potential(self, info):
        native = self.env.native
        data = native.sim.data
        distance = np.linalg.norm(data.site_xpos[native.robots[0].eef_site_id] - data.geom_xpos[self.handle])
        remaining = np.clip(info["goal_gap"] / 0.14, 0, 1)
        return float(-0.35 * np.tanh(distance / 0.18) - 0.65 * remaining)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous = self.potential(info)
        self.native_return = 0.0
        return observation, info

    def step(self, action):
        observation, native_reward, terminated, truncated, info = self.env.step(action)
        # SB3 bootstraps time limits, so only a true terminal uses zero potential.
        current = 0.0 if terminated else self.potential(info)
        reward = native_reward + GAMMA * current - self.previous
        self.previous = current
        self.native_return += native_reward
        return observation, reward, terminated, truncated, dict(info, native_return=self.native_return)


def training_env(horizon, monitor_path):
    wrapped = ProgressReward(LadderEnv("open_drawer", "train", horizon, vision=True))
    return Monitor(wrapped, filename=monitor_path, info_keywords=("is_success", "goal_gap", "native_return"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    raw_config = args.config.read_bytes()
    config = json.loads(raw_config)
    evidence = ROOT / "doc/results/task_ladder/open_drawer_visual_long/evidence.zip"
    with zipfile.ZipFile(evidence) as archive:
        control = json.loads(archive.read(f"seed{args.seed}/manifest.json"))
    expected = dict(control["config"], reward=REWARD,
                    reward_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    params = control["ppo"]
    if (config != expected or config["fingerprint"] != fingerprint()
            or params["gamma"] != GAMMA or params["seed"] != args.seed
            or not torch.cuda.is_available()):
        raise ValueError("Reward study differs from the matched visual control")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(control, config=config, reward=REWARD, config_sha256=hashlib.sha256(raw_config).hexdigest(),
                    control_commit=control["project_commit"],
                    project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    project_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"]).strip()))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train = VecNormalize(SubprocVecEnv([partial(training_env, config["horizon"], str(args.output / f"train_{i}"))
                                        for i in range(config["envs"])], start_method="spawn"),
                         norm_obs_keys=["state"], norm_reward=False)
    try:
        evaluation = VecNormalize(DummyVecEnv([partial(make_env, "open_drawer", "validation",
                                                       config["horizon"], True)]),
                                  training=False, norm_obs_keys=["state"], norm_reward=False)
        try:
            policy = PPO("MultiInputPolicy", train, verbose=1, **params)
            policy.set_logger(configure(str(args.output), ["stdout", "csv"]))
            policy.learn(config["steps"], callback=LadderEvaluation(evaluation, args.output, config["eval_every"]))
            policy.save(args.output / "final_model")
            train.save(args.output / "final_vecnormalize.pkl")
            (args.output / "complete.json").write_text(json.dumps({"timesteps": policy.num_timesteps}))
        finally:
            evaluation.close()
    finally:
        train.close()


if __name__ == "__main__":
    main()
