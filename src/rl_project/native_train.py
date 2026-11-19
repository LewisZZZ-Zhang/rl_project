"""Run an explicitly derived hardware profile without rewriting historical configs."""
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

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import LadderEvaluation, fingerprint, make_env
from rl_project.paths import ROOT


def check_runtime_change(reference, current):
    """Permit the declared torch build change while checking source and simulator."""
    a, b = json.loads(json.dumps(reference)), json.loads(json.dumps(current))
    a["runtime_versions"].pop("torch")
    b["runtime_versions"].pop("torch")
    if a != b:
        raise ValueError("Migration changed source or simulator dependencies beyond torch")


def derive_config(reference_path, smoke=False):
    reference_path = reference_path.resolve()
    content = reference_path.read_bytes()
    config = json.loads(content)
    actual = fingerprint()
    check_runtime_change(config["fingerprint"], actual)
    config.update(source_config=str(reference_path.relative_to(ROOT)),
                  source_config_sha256=hashlib.sha256(content).hexdigest(),
                  source_fingerprint=config["fingerprint"], fingerprint=actual,
                  native_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  engineering_smoke=smoke)
    config.setdefault("retained_steps", [config["eval_every"],
        (config["steps"] // (2 * config["eval_every"])) * config["eval_every"]])
    if smoke:
        config.update(phase="engineering", seeds=[997, 998, 999], steps=2048, eval_every=1024,
                      horizon=8, retained_steps=[1024])
    return config


def training_env(config, path):
    env = LadderEnv(config["task"], "train", config["horizon"],
                    config["observation_mode"] == "proprio8_rgb")
    reward = config["reward"]
    if reward == "drawer_reach_pull_potential_v1":
        from rl_project.reward_train import ProgressReward
        env = ProgressReward(env)
    elif reward == "bowl_reach_place_potential_v1":
        from rl_project.bowl_reward_train import BowlProgressReward
        env = BowlProgressReward(env)
    elif reward != "original_sparse":
        env.close()
        raise ValueError("Unsupported reward")
    keys = ("is_success", "goal_gap")
    if reward != "original_sparse":
        keys += ("native_return",)
    return Monitor(env, filename=path, info_keywords=keys)


class NativeEvaluation(LadderEvaluation):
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
    expected = derive_config(ROOT / config["source_config"], config["engineering_smoke"])
    if config != expected or args.seed not in config["seeds"]:
        parser.error("Native profile differs from its source or actual runtime")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA profile requires an available GPU")
    reward_files = {"drawer_reach_pull_potential_v1": "reward_train.py",
                    "bowl_reach_place_potential_v1": "bowl_reward_train.py"}
    if config["reward"] in reward_files:
        path = ROOT / "src/rl_project" / reward_files[config["reward"]]
        if hashlib.sha256(path.read_bytes()).hexdigest() != config["reward_source_sha256"]:
            parser.error("Reward source differs from the original protocol")
    if "terminal_reward_source_sha256" in config:
        path = ROOT / "src/rl_project/reward_train.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != config["terminal_reward_source_sha256"]:
            parser.error("Terminal reward handling differs from the original protocol")
    vision = config["observation_mode"] == "proprio8_rgb"
    kwargs = {"net_arch": {"pi": [64, 64], "vf": [64, 64]}}
    if vision:
        kwargs["features_extractor_kwargs"] = {"cnn_output_dim": 128}
    params = dict(learning_rate=config["learning_rate"], n_steps=256, batch_size=256,
                  n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                  vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=kwargs,
                  seed=args.seed, device=config["device"])
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, config_sha256=hashlib.sha256(content).hexdigest(), ppo=params,
                    seed=args.seed, fingerprint=fingerprint(), reward=config["reward"],
                    observation_mode=config["observation_mode"], observation_dim=8,
                    environment_protocol="v2", image_shape=[3, 84, 84] if vision else None,
                    visual_encoder="two scratch NatureCNNs, 128 features each" if vision else None,
                    test_evaluated=False, checkpoint_selection="fixed-budget final",
                    project_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    project_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"]).strip()))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / "src/rl_project", args.output / "source", ignore=shutil.ignore_patterns("__pycache__"))
    torch.set_num_threads(1)
    train = evaluation = callback = None
    norm = {"norm_obs_keys": ["state"]} if vision else {}
    try:
        train = VecNormalize(SubprocVecEnv([
            partial(training_env, config, str(args.output / f"train_{i}"))
            for i in range(config["envs"])], start_method="spawn"), norm_reward=False, **norm)
        evaluation = VecNormalize(DummyVecEnv([partial(make_env, config["task"], "validation",
                                                       config["horizon"], vision)]),
                                  training=False, norm_reward=False, **norm)
        model = PPO("MultiInputPolicy" if vision else "MlpPolicy", train, verbose=1, **params)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = NativeEvaluation(evaluation, args.output, config["eval_every"], config.get("retained_steps", []))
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
