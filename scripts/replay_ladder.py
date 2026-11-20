"""Replay the fixed first seed on three fixed validation states, with optional video."""

import argparse
import hashlib
import json
from pathlib import Path

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--allow-torch-version-change", action="store_true",
                        help="Migration check only: permit a different torch build and record both runtimes")
    parser.add_argument("--intermediate-step", type=int,
                        help="Replay a copied scheduled checkpoint, loading latest_model and its matching statistics")
    parser.add_argument("--action-seed", type=int,
                        help="Sample actions for an exploration replay. Default uses the deterministic policy.")
    parser.add_argument("--additional-seed", action="store_true",
                        help="Explicit supplementary replay of another planned seed; label as post-hoc coverage")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    config = manifest["config"]
    step = config["steps"]
    prefix = "final"
    if args.intermediate_step is None:
        if json.loads((args.run / "complete.json").read_text())["timesteps"] != step:
            raise ValueError("Incomplete run")
    else:
        step = args.intermediate_step
        if not 0 < step < config["steps"] or step % config["eval_every"]:
            raise ValueError("Expected a scheduled intermediate checkpoint")
        prefix = "latest"
    actual_runtime = fingerprint()
    if config["fingerprint"] != actual_runtime:
        if not args.allow_torch_version_change:
            raise ValueError("Replay source/runtime differs from training")
        from rl_project.native_train import check_runtime_change
        check_runtime_change(config["fingerprint"], actual_runtime)
    if manifest["seed"] not in config["seeds"]:
        raise ValueError("Replay seed is not in the frozen configuration")
    if manifest["seed"] != config["seeds"][0] and not args.additional_seed:
        raise ValueError("Replay must use predetermined first seed")
    if args.additional_seed and manifest["seed"] == config["seeds"][0]:
        raise ValueError("The first seed already belongs to the predetermined replay set")
    vision = config["observation_mode"] == "proprio8_rgb"
    encoder = None
    env_class = LadderEnv
    if 'visual_representation' in config:
        if config.get('experiment') == 'bowl_native224_siglip_target_kl_v1':
            from rl_project.siglip_resolution_train import load_encoder
            from rl_project.siglip_resolution import Native224LadderEnv
            env_class = Native224LadderEnv
        else:
            from rl_project.siglip_train import load_encoder
        encoder = load_encoder(config)
    raw = DummyVecEnv([lambda: env_class(config["task"], "validation", config["horizon"],
                                       vision, render_mode="rgb_array")])
    env = VecNormalize.load(args.run / f"{prefix}_vecnormalize.pkl", raw)
    env.training, env.norm_reward = False, False
    device = config["device"] if prefix == "final" else "cpu"
    model = PPO.load(args.run / f"{prefix}_model.zip", device=device)
    if prefix == "latest":
        state_rms = env.obs_rms["state"] if vision else env.obs_rms
        if round(state_rms.count) != step + config["envs"] + config.get("bc_initialization",{}).get("selected_transitions",0):
            raise ValueError("Intermediate normalization and model steps differ")
    if model.num_timesteps != step:
        raise ValueError("Checkpoint budget mismatch")
    if vision:
        assert model.observation_space["state"].shape == (8,)
        assert set(env.obs_rms) == {"state"}
    else:
        assert model.observation_space.shape == env.obs_rms.mean.shape == (8,)
        assert model.policy.mlp_extractor.policy_net[0].in_features == 8
        assert model.policy.mlp_extractor.value_net[0].in_features == 8
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        for state_id in (30, 31, 32):
            env.seed(10000 + state_id - 30)
            env.set_options({"initial_state_id": state_id})
            obs = env.reset()
            if encoder is not None:
                obs = encoder.encode_observations(obs)
            if args.action_seed is not None:
                import torch
                torch.manual_seed(args.action_seed + state_id - 30)
            native_env = raw.envs[0]
            initial = native_env._info()
            frame = native_env.render()
            imageio.imwrite(args.output / f"state_{state_id}_initial.png", frame)
            writer = (imageio.get_writer(args.output / f"state_{state_id}.mp4", fps=20)
                      if args.video else None)
            trajectory, total = [], 0.0
            try:
                if writer:
                    writer.append_data(frame)
                for step in range(config["horizon"]):
                    if model.use_sde:
                        if config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1':
                            from rl_project.squashed_gsde import refresh_replay_noise, validate_replay_exploration
                        else:
                            from rl_project.gsde import refresh_replay_noise, validate_replay_exploration
                        if step == 0:
                            validate_replay_exploration(model,config)
                        refresh_replay_noise(model,step,args.action_seed is not None)
                    action, _ = model.predict(obs, deterministic=args.action_seed is None)
                    # Step raw env to preserve terminal frame before VecEnv auto-reset.
                    raw_obs, reward, done, truncated, info = native_env.step(action[0])
                    total += reward
                    trajectory.append({"step": step + 1, "action": action[0].tolist(),
                                       "reward": reward, **info})
                    if writer:
                        writer.append_data(native_env.render())
                    if done or truncated:
                        break
                    batched = ({k: v[None] for k, v in raw_obs.items()} if vision else raw_obs[None])
                    obs = env.normalize_obs(batched)
                    if encoder is not None:
                        obs = encoder.encode_observations(obs)
                imageio.imwrite(args.output / f"state_{state_id}_final.png", native_env.render())
                results.append({"initial_state_id": state_id, "initial": initial, "final": info,
                                "steps": step + 1, "return": total})
                (args.output / f"state_{state_id}_trajectory.json").write_text(json.dumps(trajectory, indent=2))
            finally:
                if writer:
                    writer.close()
        report = {"seed": manifest["seed"], "observation_mode": config["observation_mode"],
                  "selection": "supplementary coverage of remaining planned seeds" if args.additional_seed else "predetermined first seed",
                  "training_fingerprint": config["fingerprint"], "replay_fingerprint": actual_runtime,
                  "torch_version_change_authorized": args.allow_torch_version_change,
                  "action_mode": "sampled" if args.action_seed is not None else "deterministic",
                  "action_seed_base": args.action_seed, "checkpoint_steps": model.num_timesteps, "inference_device": device, "checkpoint_kind": prefix,
                  "model_sha256": hashlib.sha256((args.run / f"{prefix}_model.zip").read_bytes()).hexdigest(),
                  "episodes": results}
        if encoder is not None:
            report['visual_representation'] = config['visual_representation']
            report['encoder_device'] = 'cuda'
        if 'exploration' in config:
            report['exploration'] = config['exploration']
            report['sampled_noise_refresh'] = 'episode step 0, then every 8 steps; fixed per-episode action RNG'
        (args.output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
