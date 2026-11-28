"""Compare reused/fresh simulator resets without exposing physics to the policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from rl_project.report_native_env import ReportNativeEnv


def snapshot(env, obs):
    """Copy images, proprioception and diagnostic-only simulator arrays."""
    result = {key: value.copy() for key, value in obs.items()}
    for key in ("qpos", "qvel", "ctrl"):
        result["data_" + key] = getattr(env.native.sim.data, key).copy()
    for key in ("body_pos", "body_quat", "geom_pos", "geom_rgba", "light_pos"):
        result["model_" + key] = getattr(env.native.sim.model, key).copy()
    return result


def main():
    """Replay the probe's first episode and compare the next reset to a fresh env."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = []
    for task in ("T1", "T2", "T3", "T4"):
        reused = ReportNativeEnv(task, "official50", 400)
        try:
            reused.reset(seed=7030, options={"initial_state_id": 30})
            with np.load(args.probe / task / "serial/state30.npz") as trace:
                for action in trace["actions"]:
                    reused.step(action)
            obs, _ = reused.reset(seed=7031, options={"initial_state_id": 31})
            a = snapshot(reused, obs)
            reused_count = len(reused.native.object_property_initializers)
        finally:
            reused.close()
        fresh = ReportNativeEnv(task, "official50", 400)
        try:
            obs, _ = fresh.reset(seed=7031, options={"initial_state_id": 31})
            b = snapshot(fresh, obs)
            fresh_count = len(fresh.native.object_property_initializers)
        finally:
            fresh.close()
        differences = {
            key: dict(exact=np.array_equal(a[key], b[key]),
                      max_abs=float(np.max(np.abs(a[key].astype(float) - b[key].astype(float)))),
                      differing_values=int(np.count_nonzero(a[key] != b[key])))
            for key in a
        }
        rows.append(dict(task=task, reused_initializer_count=reused_count,
                         fresh_initializer_count=fresh_count, differences=differences))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(engineering_only=True, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
