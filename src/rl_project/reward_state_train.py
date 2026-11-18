"""Matched state-only reward ablation using the frozen visual reward wrapper."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project import reward_train
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import LadderEvaluation, fingerprint, make_env
from rl_project.paths import ROOT


def training_env(horizon, monitor_path):
    return Monitor(reward_train.ProgressReward(LadderEnv("open_drawer", "train", horizon)),
                   filename=monitor_path, info_keywords=("is_success", "goal_gap", "native_return"))


def matched_config(control):
    return dict(control["config"], reward=reward_train.REWARD,
                reward_source_sha256=hashlib.sha256(Path(reward_train.__file__).read_bytes()).hexdigest(),
                trainer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class StateRewardEvaluation(LadderEvaluation):
    """Retain the planned early and middle policies for later matched replays."""

    def _evaluate_policy(self):
        super()._evaluate_policy()
        if self.num_timesteps in (100352, 501760):
            destination = self.output / "checkpoints" / f"step{self.num_timesteps}"
            destination.mkdir(parents=True, exist_ok=False)
            for name in ("manifest.json", "latest_model.zip", "latest_vecnormalize.pkl", "validation.csv"):
                shutil.copy2(self.output / name, destination / name)


def train(config, params, output):
    torch.set_num_threads(1)
    train_env = eval_env = callback = None
    try:
        train_env = VecNormalize(SubprocVecEnv([
            partial(training_env, config["horizon"], str(output / f"train_{i}"))
            for i in range(config["envs"])], start_method="spawn"), norm_reward=False)
        eval_env = VecNormalize(DummyVecEnv([partial(make_env, "open_drawer", "validation",
                                                     config["horizon"])]),
                                training=False, norm_reward=False)
        policy = PPO("MlpPolicy", train_env, verbose=1, **params)
        policy.set_logger(configure(str(output), ["stdout", "csv"]))
        callback = StateRewardEvaluation(eval_env, output, config["eval_every"])
        policy.learn(config["steps"], callback=callback)
        policy.save(output / "final_model")
        train_env.save(output / "final_vecnormalize.pkl")
        (output / "complete.json").write_text(json.dumps({"timesteps": policy.num_timesteps}))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train_env, eval_env):
            if env is not None:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    evidence = ROOT / "doc/results/task_ladder/open_drawer_proprio_long/evidence.zip"
    with zipfile.ZipFile(evidence) as archive:
        control = json.loads(archive.read(f"seed{args.seed}/manifest.json"))
    if (config != matched_config(control) or config["fingerprint"] != fingerprint()
            or control["ppo"]["gamma"] != reward_train.GAMMA
            or args.seed not in config["seeds"] or config["device"] != "cpu"):
        parser.error("State reward run differs from frozen control or reward source")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(control, config=config, reward=reward_train.REWARD,
                    config_sha256=hashlib.sha256(content).hexdigest(),
                    control_commit=control["project_commit"],
                    project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    project_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"]).strip()))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    train(config, control["ppo"], args.output)


if __name__ == "__main__":
    main()
