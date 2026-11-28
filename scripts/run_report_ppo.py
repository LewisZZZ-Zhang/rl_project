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


def evaluate(model, norm, encoder, task, horizon, output, ids, video_ids, seed,
             repeat_count=1, scope=None, deterministic=True):
    """Evaluate fixed official initial states, stopping at the first native success."""
    if not ids or len(set(ids)) != len(ids) or repeat_count < 1:
        raise ValueError("Use distinct initial-state IDs and an explicit positive repeat count")
    episode_plan = [(repeat, sid) for repeat in range(repeat_count) for sid in ids]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    numpy_state, python_state = np.random.get_state(), random.getstate()
    torch_state = torch.get_rng_state() if not deterministic else None
    cuda_states = torch.cuda.get_rng_state_all() if not deterministic and torch.cuda.is_available() else None
    env = ReportNativeEnv(task, "official50", horizon)
    rows = []
    started = time.time()
    model.policy.set_training_mode(False)
    try:
        for repeat, sid in episode_plan:
            episode_seed = seed + sid + repeat * 50
            if not deterministic:
                torch.manual_seed(episode_seed)
            stem = f"state{sid}" if repeat_count == 1 else f"state{sid}_repeat{repeat}"
            obs, _ = env.reset(seed=episode_seed, options={"initial_state_id": sid})
            actions, states, successes = [], [obs["state"].copy()], [False]
            total_reward = 0.0
            record_video = sid in video_ids and repeat == 0
            writer = imageio.get_writer(output / f"{stem}.mp4", fps=20) if record_video else None
            try:
                if writer:
                    writer.append_data(np.concatenate([obs[k].transpose(1, 2, 0) for k in ("agentview", "wrist")], axis=1))
                for step in range(1, horizon + 1):
                    batch = norm.normalize_obs({key: value[None] for key, value in obs.items()})
                    encoded = encoder.encode_observations(batch, [env.instruction])
                    action = model.predict(encoded, deterministic=deterministic)[0][0]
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
            trace = output / f"{stem}.npz"
            np.savez_compressed(trace, actions=np.stack(actions), state=np.stack(states), success=np.asarray(successes))
            video_frames = None
            if record_video:
                with imageio.get_reader(output / f"{stem}.mp4") as video:
                    video_frames = video.count_frames()
                assert video_frames == step + 1
            rows.append(dict(initial_state_id=sid, repeat=repeat, seed=episode_seed, steps=step, success=bool(terminated),
                             timeout=bool(truncated), return_value=total_reward,
                             video=f"{stem}.mp4" if record_video else None, video_frames=video_frames,
                             trace=trace.name, trace_sha256=sha(trace)))
            result = dict(complete=len(rows) == len(episode_plan), task=task, policy_steps=int(model.num_timesteps),
                          episodes=rows, planned_episodes=len(episode_plan), completed_episodes=len(rows),
                          successes=sum(row["success"] for row in rows),
                          success_rate=float(np.mean([row["success"] for row in rows])),
                          mean_return=float(np.mean([row["return_value"] for row in rows])),
                          elapsed_seconds=time.time() - started, official_success=True,
                          action_selection='deterministic' if deterministic else 'stochastic',
                          unique_initial_states=len(ids), repeat_count=repeat_count,
                          scope=scope or ("official50 includes training states" if len(ids) == 50
                                           else "development states; not heldout test"))
            write(output / "summary.json", result)
        encoder.assert_frozen()
        return result
    finally:
        env.close()
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if torch_state is not None:
            torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def evaluation_settings(config):
    """Every research checkpoint uses each of the 50 official states exactly once."""
    if config["phase"] not in ("development_not_course_five_seed", "formal_five_seed"):
        raise ValueError("Unknown experiment phase")
    if config.get('research_evaluation_protocol') != 'official50_every_checkpoint_v2':
        raise ValueError('Explicit official50_every_checkpoint_v2 registration is required')
    required = dict(initial_states=list(range(50)), repeat_count=1, video_ids=[30, 31, 32])
    if config.get('evaluation') != required:
        raise ValueError('Every research evaluation requires official states 0..49 once; re-register legacy 10-state configs')
    return dict(ids=required['initial_states'], repeat_count=1, video_ids=required['video_ids'],
                scope='official50 unique initial states; includes training states; protocol v2')


class ReportCallback(BaseCallback):
    """Save actual episode statistics, progress and fixed development checkpoints."""

    def __init__(self, output, config, norm, encoder):
        """Bind the current normalization and frozen encoder without copying weights."""
        super().__init__()
        self.output, self.config, self.norm, self.encoder = Path(output), config, norm, encoder
        self.started = time.time()
        self.retained = set()
        self.checkpoints = set(config.get("evaluation_steps", config.get("development_eval_steps", []))
                               + [config["total_timesteps"] // 2])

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
                     folder / "evaluation", seed=self.config["evaluation_seed"],
                     **evaluation_settings(self.config))
            self.retained.add(step)

    def _on_rollout_end(self):
        """Write one progress record per rollout; external checks remain every 1800s."""
        steps = self.model.num_timesteps
        progress = dict(running=True, stage="training", pid=os.getpid(), steps=steps,
                        target=self.config["total_timesteps"], elapsed_seconds=time.time() - self.started,
                        completed_rollouts=steps // (self.config["n_envs"] * self.config["ppo"]["n_steps"]),
                        recorded_at=time.time())
        write(self.output / "progress.json", progress)


def configure_computation(config):
    """Opt in to reproducible CUDA updates before initializing any CUDA context."""
    enabled = config.get('deterministic_computation',False)
    if not isinstance(enabled,bool):
        raise ValueError('deterministic_computation must be an explicit boolean')
    if enabled:
        if torch.cuda.is_initialized():
            raise RuntimeError('Configure deterministic computation before CUDA initialization')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(enabled)
    return dict(requested=enabled,algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                scope='same software/hardware; long-run reproducibility requires paired verification')


def train(config, output, device):
    """Run fixed-budget standard PPO with a registered development or formal scope."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if config["initialization"] not in ("random", "bc") or config["auxiliary_bc"] or config["reward"] != "libero_native":
        raise ValueError("Require random/BC initialization, native rewards and no auxiliary BC")
    if (config["initialization"] == "bc") != ("bc" in config):
        raise ValueError("BC configuration must be explicit and exclusive to BC initialization")
    eval_settings = evaluation_settings(config)
    computation = configure_computation(config)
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
        bc_result = None
        if config["initialization"] == "bc":
            from rl_project.multimodal_bc import initialize_actor
            write(output / "progress.json", dict(running=True, stage="bc_initialization", steps=0, pid=os.getpid()))
            bc_result = initialize_actor(model, norm, config["bc"], output, config["task"], config["seed"])
            encoder.assert_frozen()
        if config.get('initial_action_std') is not None:
            std=float(config['initial_action_std'])
            if not np.isfinite(std) or std<=0:
                raise ValueError('Initial action standard deviation must be positive and finite')
            with torch.no_grad():model.policy.log_std.fill_(np.log(std))
        norm.training=not config.get('freeze_state_normalization',False)
        initial_rms=(norm.obs_rms['state'].count,norm.obs_rms['state'].mean.copy(),norm.obs_rms['state'].var.copy())
        protocol = dict(config, computation_policy=computation, model_parameters=parameter_counts(model.policy),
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
                        final_official_initial_states=list(range(50)),
                        bc_initialization=bc_result,
                        heldout_scope="RL training initialization only; demonstration overlap unverified" if bc_result else
                                      "held out from RL training initial states")
        write(output / "protocol.json", protocol)
        # Random initialization uses unit RMS; BC carries training-demo RMS.
        # Evaluation observations never fit normalization in either arm.
        model.save(output / "initial_model.zip")
        norm.save(output / "initial_normalization.pkl")
        write(output / "progress.json", dict(running=True, stage="initial_evaluation", steps=0, pid=os.getpid()))
        evaluate(model, norm, encoder, config["task"], config["horizon"], output / "initial_evaluation",
                 seed=config["evaluation_seed"], **eval_settings)
        callback = ReportCallback(output, config, norm, encoder)
        model.learn(config["total_timesteps"], callback=callback)
        assert model.num_timesteps == config["total_timesteps"]
        if config.get('freeze_state_normalization',False):
            rms=norm.obs_rms['state']
            assert rms.count==initial_rms[0] and np.array_equal(rms.mean,initial_rms[1]) and np.array_equal(rms.var,initial_rms[2])
        encoder.assert_frozen()
        model.save(output / "final_model.zip")
        norm.save(output / "final_normalization.pkl")
        write(output / "progress.json", dict(running=True, stage="final_official50", steps=model.num_timesteps, pid=os.getpid()))
        final = evaluate(model, norm, encoder, config["task"], config["horizon"], output / "evaluation_official50",
                         list(range(50)), list(range(50)), config["evaluation_seed"])
        heldout = None
        write(output / "result.json", dict(complete=True, phase=config["phase"], task=config["task"],
              seed=config["seed"], steps=model.num_timesteps, success_rate=final["success_rate"],
              official50=final, heldout50=heldout, elapsed_seconds=time.time() - started,
              final_model_sha256=sha(output / "final_model.zip"),
              final_norm_sha256=sha(output / "final_normalization.pkl"),
              state_normalization_frozen=not norm.training,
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
    checkpoints = config.get("evaluation_steps", config.get("development_eval_steps", [])) + [config["total_timesteps"] // 2]
    if config["total_timesteps"] % rollout or any(step % rollout for step in checkpoints):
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
