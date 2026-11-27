"""Measure real PPO throughput and memory without publishing research scores."""

import argparse
from functools import partial
from pathlib import Path
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from run_report_ppo import make_encoder, make_environment, write
from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.multimodal_policy import policy_kwargs, parameter_counts
from rl_project.report_native_env import task_spec


def main():
    """Use four real environments and full PPO updates; discard the trained policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--seed", type=int, default=1198)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    encoder = make_encoder("cuda")
    instruction = task_spec("T1")["instruction"]
    raw = SubprocVecEnv([partial(make_environment, "T1", 400) for _ in range(4)], start_method="spawn")
    norm = VecNormalize(raw, norm_obs_keys=["state"], norm_reward=False)
    env = MultimodalVecObservations(norm, encoder, [instruction] * 4)
    try:
        model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs(), seed=args.seed,
                    device="cuda", n_steps=256, batch_size=args.batch_size, n_epochs=10,
                    learning_rate=3e-5, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, verbose=0)
        env.reset()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        model.learn(2048)
        torch.cuda.synchronize()
        ended = time.time()
        encoder.assert_frozen()
        write(args.output, dict(engineering_only=True, research_success_rate=None,
              task="T1", n_envs=4, steps=model.num_timesteps, batch_size=args.batch_size,
              n_epochs=10, seed=args.seed, training_started=started, training_ended=ended,
              elapsed_seconds=ended-started, transitions_per_second=2048/(ended-started),
              optimizer_steps=2*10*(1024//args.batch_size),
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              peak_reserved_bytes=torch.cuda.max_memory_reserved(),
              parameters=parameter_counts(model.policy), gpu=torch.cuda.get_device_name(0)))
    finally:
        env.close()


if __name__ == "__main__":
    main()
