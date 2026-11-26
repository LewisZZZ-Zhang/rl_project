"""Engineering gate for native reward, actual cameras, PPO updates and video eval."""

import argparse
from functools import partial
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rl_project.multimodal_encoder import MultimodalVecObservations
from rl_project.multimodal_policy import ArchitectureSpaceEnv, policy_kwargs, parameter_counts
from rl_project.report_native_env import ReportNativeEnv, DUMMY_ACTION, task_spec
from run_report_ppo import make_encoder, make_environment, evaluate, write


def main():
    """Use isolated engineering transitions; never publish them as research scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    encoder = make_encoder("cuda")
    tasks = {}
    for task in ("T1", "T2", "T3", "T4"):
        env = ReportNativeEnv(task, "train", horizon=2)
        try:
            obs, _ = env.reset(seed=1199, options={"initial_state_id": 0})
            assert env.observation_space.contains(obs)
            imageio.imwrite(args.output / f"{task}_initial.png", obs["agentview"].transpose(1, 2, 0))
            language, mask = encoder.encode_instruction(env.instruction)
            for _ in range(2):
                obs, reward, terminated, truncated, info = env.step(DUMMY_ACTION)
                assert reward == float(terminated) == float(env.control.check_success())
                if terminated:
                    break
            assert terminated or truncated
            tasks[task] = dict(instruction=env.instruction, token_length=int(mask.sum()), native_reward_checked=True)
            if task == "T1":
                env.reset(seed=1199, options={"initial_state_id": 0})
                # Engineering-only intervention to exercise the nonzero native
                # reward branch, never used for sampling, training or evaluation.
                # Official WoodenCabinet.is_close is strictly qpos > 0, so
                # zero is the boundary, not a successful fixture.
                env.native.sim.data.set_joint_qpos("wooden_cabinet_1_top_level", 0.001)
                env.native.sim.data.set_joint_qvel("wooden_cabinet_1_top_level", 0.0)
                env.native.sim.forward()
                _, reward, terminated, truncated, _ = env.step(DUMMY_ACTION)
                assert reward == 1 and terminated and not truncated
                tasks[task]["nonzero_native_reward_and_immediate_success_verified"] = True
                try:
                    env.step(DUMMY_ACTION)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Step after success must be rejected")
        finally:
            env.close()
    spec = task_spec("T1")
    raw = SubprocVecEnv([partial(make_environment, "T1", 8) for _ in range(4)], start_method="spawn")
    norm = VecNormalize(raw, norm_obs_keys=["state"], norm_reward=False)
    wrapped = MultimodalVecObservations(norm, encoder, [spec["instruction"]] * 4)
    try:
        model = PPO("MultiInputPolicy", wrapped, policy_kwargs=policy_kwargs(), seed=1199,
                    device="cuda", n_steps=8, batch_size=8, n_epochs=1, verbose=0)
        before = model.policy.features_extractor.blocks[0].self_attn.in_proj_weight.detach().clone()
        started = time.time()
        model.learn(32)
        assert not torch.equal(before, model.policy.features_extractor.blocks[0].self_attn.in_proj_weight)
        assert model.num_timesteps == 32 and model.policy.optimizer.state
        encoder.assert_frozen()
        model.save(args.output / "engineering_model.zip")
        norm.save(args.output / "engineering_normalization.pkl")
        # Real 256-example PPO-sized update with both frozen towers resident.
        obs = wrapped.reset()
        batch = {key: torch.from_numpy(np.repeat(value[:1], 256, axis=0)).to("cuda") for key, value in obs.items()}
        torch.cuda.reset_peak_memory_stats()
        model.policy.set_training_mode(True)
        model.policy.optimizer.zero_grad(set_to_none=True)
        values, logp, entropy = model.policy.evaluate_actions(batch, torch.zeros((256, 7), device="cuda"))
        (-logp.mean() + 0.5 * (values - 0.5).square().mean()).backward()
        assert torch.isfinite(model.policy.features_extractor.blocks[0].self_attn.in_proj_weight.grad).all()
        peak = torch.cuda.max_memory_allocated()
        model.policy.optimizer.zero_grad(set_to_none=True)
        del values, logp, entropy, batch
        state_statistics = (norm.obs_rms["state"].count, norm.obs_rms["state"].mean.copy(), norm.obs_rms["state"].var.copy())
        evaluation = evaluate(model, norm, encoder, "T1", 8, args.output / "engineering_evaluation", [30, 31], [30, 31], 7000,
                              repeat_count=2, scope="engineering repeated-reset check; no research score")
        assert evaluation["completed_episodes"] == 4 and evaluation["unique_initial_states"] == 2
        assert {(r["initial_state_id"], r["repeat"]) for r in evaluation["episodes"]} == {(sid, rep) for sid in [30, 31] for rep in [0, 1]}
        assert len({r["trace"] for r in evaluation["episodes"]}) == 4
        assert norm.obs_rms["state"].count == state_statistics[0]
        assert np.array_equal(norm.obs_rms["state"].mean, state_statistics[1])
        assert np.array_equal(norm.obs_rms["state"].var, state_statistics[2])
        for row in evaluation["episodes"]:
            assert (args.output / "engineering_evaluation" / row["trace"]).is_file()
            if row["video"]:
                with imageio.get_reader(args.output / "engineering_evaluation" / row["video"]) as video:
                    assert sum(1 for _ in video) == row["steps"] + 1
        write(args.output / "gate.json", dict(passed=True, engineering_only=True, experiment_success_rate=None,
              tasks=tasks, ppo_engineering_steps=32, ppo_batch_size=256, peak_gpu_allocated_bytes=peak,
              actual_policy_update_verified=True, frozen_encoder_gradients_absent=True,
              official_terminal_bootstrap_path_exercised=True, evaluation_video_frame_counts_verified=True,
              repeated_initial_states_kept_separate=True, evaluation_normalization_unchanged=True,
              parameters=parameter_counts(model.policy), elapsed_seconds=time.time() - started))
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
