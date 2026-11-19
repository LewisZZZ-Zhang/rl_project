"""Visual PPO bowl-placement progression with a frozen reach/place potential."""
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

from rl_project import reward_train
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import LadderEvaluation, fingerprint, make_env
from rl_project.paths import ROOT

REWARD = "bowl_reach_place_potential_v1"


class BowlProgressReward(reward_train.ProgressReward):
    """Reuse the audited terminal/timeout logic with a bowl-specific potential."""

    def __init__(self, env):
        gym.Wrapper.__init__(self, env)
        if env.task != "place_bowl" or env.split != "train":
            raise ValueError("Bowl shaping requires its training environment")
        self.bowl = env.native.obj_body_id["akita_black_bowl_1"]

    def potential(self, info):
        native = self.env.native
        data = native.sim.data
        reach = np.linalg.norm(data.site_xpos[native.robots[0].eef_site_id] - data.body_xpos[self.bowl])
        return float(-0.35 * np.tanh(reach / 0.18) - 0.65 * np.tanh(info["goal_gap"] / 0.30))


def training_env(horizon, path):
    return Monitor(BowlProgressReward(LadderEnv("place_bowl", "train", horizon, vision=True)),
                   filename=path, info_keywords=("is_success", "goal_gap", "native_return"))


def protocol(budget="short"):
    config = json.loads((ROOT / "configs/ladder-place-bowl-visual-long.json").read_text())
    if budget == "smoke":
        config.update(phase="engineering", seeds=[997], steps=1024, horizon=8,
                      eval_every=1024, retained_steps=[])
    elif budget == "short":
        config.update(steps=200704, eval_every=20480, retained_steps=[20480, 102400])
    elif budget == "long":
        config["retained_steps"] = [100352, 501760]
    else:
        raise ValueError("Unknown budget")
    config.update(reward=REWARD,
                  reward_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  terminal_reward_source_sha256=hashlib.sha256(Path(reward_train.__file__).read_bytes()).hexdigest())
    return config


class BowlEvaluation(LadderEvaluation):
    def __init__(self, env, output, interval, retained):
        super().__init__(env, output, interval)
        self.retained = retained

    def _evaluate_policy(self):
        super()._evaluate_policy()
        if self.num_timesteps in self.retained:
            destination = self.output / "checkpoints" / f"step{self.num_timesteps}"
            destination.mkdir(parents=True, exist_ok=False)
            for name in ("manifest.json", "latest_model.zip", "latest_vecnormalize.pkl", "validation.csv"):
                shutil.copy2(self.output / name, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    if (config not in [protocol(b) for b in ("short", "long", "smoke")]
            or args.seed not in config["seeds"] or config["fingerprint"] != fingerprint()
            or not torch.cuda.is_available()):
        parser.error("Bowl run differs from frozen protocol or CUDA runtime")
    with zipfile.ZipFile(ROOT / "doc/results/task_ladder/open_drawer_visual_long/evidence.zip") as z:
        params = json.loads(z.read("seed601/manifest.json"))["ppo"]
    params["seed"] = args.seed
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, config_sha256=hashlib.sha256(content).hexdigest(),
                    seed=args.seed, ppo=params, fingerprint=fingerprint(), reward=REWARD,
                    observation_mode=config["observation_mode"], observation_dim=8,
                    project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    project_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"]).strip()),
                    test_evaluated=False, checkpoint_selection="fixed-budget final",
                    image_shape=[3, 84, 84], visual_encoder="two scratch NatureCNNs, 128 features each")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train = evaluation = callback = None
    try:
        train = VecNormalize(SubprocVecEnv([
            partial(training_env, config["horizon"], str(args.output / f"train_{i}"))
            for i in range(config["envs"])], start_method="spawn"),
            norm_obs_keys=["state"], norm_reward=False)
        evaluation = VecNormalize(DummyVecEnv([partial(make_env, "place_bowl", "validation",
                                                       config["horizon"], True)]),
                                  training=False, norm_obs_keys=["state"], norm_reward=False)
        model = PPO("MultiInputPolicy", train, verbose=1, **params)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = BowlEvaluation(evaluation, args.output, config["eval_every"], config["retained_steps"])
        model.learn(config["steps"], callback=callback)
        model.save(args.output / "final_model")
        train.save(args.output / "final_vecnormalize.pkl")
        (args.output / "complete.json").write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train, evaluation):
            if env is not None:
                env.close()


if __name__ == "__main__":
    main()
