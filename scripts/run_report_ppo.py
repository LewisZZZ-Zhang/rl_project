"""Native-reward multimodal PPO, with fixed checkpoints, official evaluation and videos."""

import argparse
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.multimodal_encoder import FrozenMultimodalEncoder, MultimodalVecObservations, SIGLIP_REVISION
from rl_project.multimodal_policy import policy_kwargs, parameter_counts
from rl_project.paths import ROOT
from rl_project.report_native_env import ReportNativeEnv, task_spec


def write(path, data):
    """Atomically publish complete JSON, leaving videos/weights outside Git."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha(path):
    """Hash checkpoints or assets using bounded host memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_encoder(device):
    """Use the same pinned native224/padding64 encoder in every experiment phase."""
    return FrozenMultimodalEncoder(
        ROOT / ".runtime/models/siglip-base-patch16-224" / SIGLIP_REVISION,
        ROOT / ".runtime/models/siglip-text-tokenizer" / SIGLIP_REVISION,
        device=device, precision="bfloat16" if device.startswith("cuda") else "float32",
    )


def make_environment(task, horizon):
    """Construct an independently seeded training environment and episode monitor."""
    return Monitor(ReportNativeEnv(task, "train", horizon), info_keywords=("is_success", "initial_state_id"))


def evaluate(model, norm, encoder, task, horizon, output, ids, video_ids, seed):
    """Evaluate fixed official initial states, stopping at the first native success."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    numpy_state, python_state = np.random.get_state(), random.getstate()
    env = ReportNativeEnv(task, "official50", horizon)
    rows = []
    started = time.time()
    model.policy.set_training_mode(False)
    try:
        for sid in ids:
            obs, _ = env.reset(seed=seed + sid, options={"initial_state_id": sid})
            actions, states, successes = [], [obs["state"].copy()], [False]
            total_reward = 0.0
            writer = imageio.get_writer(output / f"state{sid}.mp4", fps=20) if sid in video_ids else None
            try:
                if writer:
                    writer.append_data(np.concatenate([obs[k].transpose(1, 2, 0) for k in ("agentview", "wrist")], axis=1))
                for step in range(1, horizon + 1):
                    batch = norm.normalize_obs({key: value[None] for key, value in obs.items()})
                    encoded = encoder.encode_observations(batch, [env.instruction])
                    action = model.predict(encoded, deterministic=True)[0][0]
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert info["is_success"] == terminated and reward == float(terminated)
                    total_reward += reward
                    actions.append(action.copy())
                    states.append(obs["state"].copy())
                    successes.append(terminated)
                    if writer:
                        writer.append_data(np.concatenate([obs[k].transpose(1, 2, 0) for k in ("agentview", "wrist")], axis=1))
                    if terminated or truncated:
                        break
            finally:
                if writer:
                    writer.close()
            assert terminated or (truncated and step == horizon)
            assert total_reward == float(terminated) and not any(successes[:-1])
            trace = output / f"state{sid}.npz"
            np.savez_compressed(trace, actions=np.stack(actions), state=np.stack(states), success=np.asarray(successes))
            video_frames = None
            if sid in video_ids:
                with imageio.get_reader(output / f"state{sid}.mp4") as video:
                    video_frames = video.count_frames()
                assert video_frames == step + 1
            rows.append(dict(initial_state_id=sid, seed=seed + sid, steps=step, success=bool(terminated),
                             timeout=bool(truncated), return_value=total_reward,
                             video=f"state{sid}.mp4" if sid in video_ids else None, video_frames=video_frames,
                             trace=trace.name, trace_sha256=sha(trace)))
            result = dict(complete=len(rows) == len(ids), task=task, policy_steps=int(model.num_timesteps),
                          episodes=rows, planned_episodes=len(ids), completed_episodes=len(rows),
                          successes=sum(row["success"] for row in rows),
                          success_rate=float(np.mean([row["success"] for row in rows])),
                          mean_return=float(np.mean([row["return_value"] for row in rows])),
                          elapsed_seconds=time.time() - started, official_success=True,
                          scope="official50 includes training states" if len(ids) == 50 else "development states; not heldout test")
            write(output / "summary.json", result)
        encoder.assert_frozen()
        return result
    finally:
        env.close()
        np.random.set_state(numpy_state)
        random.setstate(python_state)


class ReportCallback(BaseCallback):
    """Save actual episode statistics, progress and fixed development checkpoints."""

    def __init__(self, output, config, norm, encoder):
        """Bind the current normalization and frozen encoder without copying weights."""
        super().__init__()
        self.output, self.config, self.norm, self.encoder = Path(output), config, norm, encoder
        self.started = time.time()
        self.retained = set()
        self.checkpoints = set(config["development_eval_steps"] + [config["total_timesteps"] // 2])

    def _on_step(self):
        """Log raw monitored returns before SB3 adds timeout bootstrap values."""
        with (self.output / "episodes.jsonl").open("a") as stream:
            for info in self.locals["infos"]:
                if "episode" in info:
                    stream.write(json.dumps(dict(step=self.num_timesteps, **info["episode"])) + "\n")
        return True

    def _on_rollout_start(self):
        """Capture post-update checkpoints at preregistered interaction counts."""
        step = self.model.num_timesteps
        if step in self.checkpoints and step not in self.retained:
            folder = self.output / f"step{step}"
            folder.mkdir(exist_ok=False)
            self.model.save(folder / "model.zip")
            self.norm.save(folder / "normalization.pkl")
            evaluate(self.model, self.norm, self.encoder, self.config["task"], self.config["horizon"],
                     folder / "evaluation", list(range(30, 40)), [30, 31, 32], self.config["evaluation_seed"])
            self.retained.add(step)

    def _on_rollout_end(self):
        """Write one progress record per rollout; external checks remain every 1800s."""
        steps = self.model.num_timesteps
        progress = dict(running=True, stage="training", pid=os.getpid(), steps=steps,
                        target=self.config["total_timesteps"], elapsed_seconds=time.time() - self.started,
                        completed_rollouts=steps // (self.config["n_envs"] * self.config["ppo"]["n_steps"]),
                        recorded_at=time.time())
        write(self.output / "progress.json", progress)


def train(config, output, device):
    """Run a fixed-budget, random-initialized standard PPO development experiment."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if config["initialization"] != "random" or config["auxiliary_bc"] or config["reward"] != "libero_native":
        raise ValueError("This runner implements random-initialized native-reward PPO only")
    torch.set_num_threads(2)
    spec = task_spec(config["task"])
    encoder = make_encoder(device)
    encoder.encode_instruction(spec["instruction"])
    factories = [partial(make_environment, config["task"], config["horizon"]) for _ in range(config["n_envs"])]
    raw = SubprocVecEnv(factories, start_method="spawn") if len(factories) > 1 else DummyVecEnv(factories)
    norm = VecNormalize(raw, norm_obs_keys=["state"], norm_reward=False, gamma=config["ppo"]["gamma"])
    env = MultimodalVecObservations(norm, encoder, [spec["instruction"]] * config["n_envs"])
    started = time.time()
    try:
        model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs(), device=device,
                    seed=config["seed"], verbose=1, **config["ppo"])
        model.set_logger(configure(str(output / "logs"), ["stdout", "csv"]))
        protocol = dict(config, model_parameters=parameter_counts(model.policy),
                        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        python=sys.executable, conda_prefix=os.environ.get("CONDA_PREFIX"),
                        instruction=spec["instruction"], bddl_sha256=sha(spec["bddl"]),
                        init_states_sha256=sha(spec["init_states"]), siglip_revision=SIGLIP_REVISION,
                        siglip_sha256=sha(encoder.model_directory / "model.safetensors"),
                        tokenizer_sha256=sha(encoder.tokenizer_directory / "spiece.model"),
                        versions={package: version(package) for package in
                                  ("torch", "stable-baselines3", "transformers", "mujoco", "robosuite", "numpy", "gymnasium")},
                        hostname=socket.gethostname(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        gpu_name=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                        success_definition="native LIBERO success, terminate immediately",
                        train_initial_states=list(range(30)), development_initial_states=list(range(30, 40)),
                        final_official_initial_states=list(range(50)))
        write(output / "protocol.json", protocol)
        # The initial evaluation uses initial RMS (zero mean/unit variance); no
        # evaluation observations are allowed to fit training normalization.
        model.save(output / "initial_model.zip")
        norm.save(output / "initial_normalization.pkl")
        write(output / "progress.json", dict(running=True, stage="initial_evaluation", steps=0, pid=os.getpid()))
        evaluate(model, norm, encoder, config["task"], config["horizon"], output / "initial_evaluation",
                 list(range(30, 40)), [30, 31, 32], config["evaluation_seed"])
        callback = ReportCallback(output, config, norm, encoder)
        model.learn(config["total_timesteps"], callback=callback)
        assert model.num_timesteps == config["total_timesteps"]
        encoder.assert_frozen()
        model.save(output / "final_model.zip")
        norm.save(output / "final_normalization.pkl")
        write(output / "progress.json", dict(running=True, stage="final_official50", steps=model.num_timesteps, pid=os.getpid()))
        final = evaluate(model, norm, encoder, config["task"], config["horizon"], output / "evaluation_official50",
                         list(range(50)), list(range(50)), config["evaluation_seed"])
        write(output / "result.json", dict(complete=True, phase=config["phase"], task=config["task"],
              seed=config["seed"], steps=model.num_timesteps, success_rate=final["success_rate"],
              official50=final, elapsed_seconds=time.time() - started,
              final_model_sha256=sha(output / "final_model.zip"),
              final_norm_sha256=sha(output / "final_normalization.pkl"),
              heldout_subset_success_rate=float(np.mean([r["success"] for r in final["episodes"] if r["initial_state_id"] >= 40]))))
        write(output / "progress.json", dict(running=False, stage="complete", complete=True, steps=model.num_timesteps))
    except BaseException as exc:
        write(output / "error.json", dict(error=repr(exc), time=time.time(), pid=os.getpid()))
        raise
    finally:
        env.close()


def main():
    """Execute only the explicitly supplied preregistered configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rollout = config["n_envs"] * config["ppo"]["n_steps"]
    if config["total_timesteps"] % rollout or any(step % rollout for step in config["development_eval_steps"]):
        raise ValueError("Budgets and evaluation checkpoints must align to complete PPO rollouts")
    try:
        train(config, args.output, args.device)
    except BaseException as exc:
        # Cover early setup errors too, while preserving an existing run directory.
        if args.output.exists() and not isinstance(exc, FileExistsError):
            write(args.output / "error.json", dict(error=repr(exc), time=time.time(), pid=os.getpid()))
        raise


if __name__ == "__main__":
    main()
