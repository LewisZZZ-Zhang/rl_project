"""Validate simulator interfaces and measure untrained task baselines."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from rl_project.env import DrawerEnv


def main():
    """Run deterministic-reset, success-boundary, and baseline checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--output", default="outputs/preflight.json")
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()
    env = DrawerEnv(horizon=args.horizon, protocol=args.protocol)
    try:
        check_env(env, warn=True)
        first, _ = env.reset(seed=17)
        second, _ = env.reset(seed=17)
        np.testing.assert_allclose(first, second, atol=1e-6)
        # A reset must also clear state left by an entire preceding action trace.
        traces = []
        for _ in range(2):
            obs, _ = env.reset(seed=10000, options={"initial_state_id": 0})
            trace = [obs.copy()]
            for _ in range(30):
                obs, _, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32))
                trace.append(obs.copy())
            traces.append(np.asarray(trace))
        np.testing.assert_array_equal(traces[0], traces[1])
        # Verify that the intended joint, not a different drawer, governs success.
        env.native.sim.data.set_joint_qpos(env.joint, 0.005)
        env.native.sim.forward()
        assert env.control.check_success()
        env.native.sim.data.set_joint_qpos(env.joint, -0.15)
        env.native.sim.forward()
        assert not env.control.check_success()
        results = []
        start = time.perf_counter()
        steps = 0
        for policy in ("zero", "random"):
            for seed in range(args.episodes):
                _, initial = env.reset(seed=seed)
                env.action_space.seed(seed)
                total = 0.0
                for length in range(1, args.horizon + 1):
                    action = np.zeros(env.action_space.shape) if policy == "zero" else env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    assert np.isfinite(obs).all() and np.isfinite(reward)
                    total += reward
                    steps += 1
                    if terminated or truncated:
                        break
                results.append({"policy": policy, "seed": seed, "length": length,
                                "return": total, "initial_drawer_qpos": initial["drawer_qpos"], **info})
        report = {"environment_protocol": args.protocol, "observation_dim": env.observation_space.shape[0],
                  "action_dim": env.action_space.shape[0],
                  "initial_state_count": len(env.states), "train_state_ids": env.state_ids,
                  "steps": steps, "seconds": time.perf_counter() - start,
                  "checks": {"gymnasium": True, "seeded_reset": True, "cross_episode_replay": True, "success_boundary": True},
                  "episodes": results}
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
