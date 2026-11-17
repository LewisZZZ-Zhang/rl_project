"""Check bowl task reset, sparse reward, success semantics and untrained baselines."""

import argparse
import json
from pathlib import Path

import numpy as np
from rl_project.bowl_env import BowlEnv, TASK
from stable_baselines3.common.env_checker import check_env


def main():
    """Save integration checks; synthetic success fixtures are never training data."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    env = BowlEnv()
    try:
        check_env(env, warn=True)
        traces = []
        for _ in range(2):
            obs, _ = env.reset(seed=17, options={"initial_state_id": 0})
            trace = [obs.copy()]
            for _ in range(30):
                obs, _, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32))
                trace.append(obs.copy())
            traces.append(np.asarray(trace))
        np.testing.assert_array_equal(*traces)
        for state_id in env.state_ids:
            obs, info = env.reset(seed=17, options={"initial_state_id": state_id})
            assert not info["is_success"] and np.isfinite(obs).all()
        # Closing the drawer alone is not the new task's success condition.
        env.reset(seed=17, options={"initial_state_id": 0})
        env.native.sim.data.set_joint_qpos(env.joint, 0.005)
        env.native.sim.forward()
        assert not env.control.check_success()
        # Teleport only in this explicit simulator fixture, then step once.
        env.reset(seed=17, options={"initial_state_id": 0})
        joint = env.native.objects_dict[env.bowl_name].joints[0]
        qpos = env.native.sim.data.get_joint_qpos(joint).copy()
        qpos[:3] = env.native.sim.data.get_site_xpos(env.site)
        env.native.sim.data.set_joint_qpos(joint, qpos)
        env.native.sim.forward()
        _, reward, terminated, truncated, _ = env.step(np.zeros(7))
        assert reward == 1 and terminated and not truncated
        results = []
        for policy in ("zero", "random"):
            for seed in (0, 1, 2):
                env.reset(seed=seed, options={"initial_state_id": seed})
                env.action_space.seed(seed)
                total = 0.0
                for length in range(1, 251):
                    action = np.zeros(7) if policy == "zero" else env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert np.isfinite(obs).all() and reward == int(terminated)
                    total += reward
                    if terminated or truncated:
                        break
                assert terminated or (truncated and length == 250)
                results.append({"policy": policy, "seed": seed, "length": length,
                                "return": total, **info})
        # Validate held-out validation states, but never reset any test state.
        validation = BowlEnv(split="validation")
        try:
            for state_id in range(30, 40):
                _, info = validation.reset(seed=17, options={"initial_state_id": state_id})
                assert not info["is_success"]
            try:
                validation.reset(options={"initial_state_id": 40})
            except ValueError:
                pass
            else:
                raise AssertionError("Test initial state was accepted")
        finally:
            validation.close()
        report = {"task": TASK, "observation_dim": 87, "action_dim": 7,
                  "checks": {"gymnasium": True, "cross_episode_replay": True,
                             "train_validation_initially_unsuccessful": True,
                             "close_only_not_success": True, "placement_fixture_reward": True,
                             "test_state_rejected": True},
                  "fixture_scope": "Synthetic placement only checks semantics; excluded from every learning result",
                  "episodes": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
