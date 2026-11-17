"""Inspect actual camera inputs under a drawer-only synthetic intervention.

This is an input diagnostic, never a training episode or official evaluation.
"""

import argparse
import json
from pathlib import Path

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from OpenGL import GL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = LadderEnv("open_drawer", "validation", 250, vision=True)
    try:
        reset_observation, _ = env.reset(seed=10000, options={"initial_state_id": 30})
        data = env.native.sim.data
        qpos_before_forward = data.qpos.copy()
        velocities = data.qvel.copy()
        # Refresh kinematics on BOTH sides, as in the door-angle diagnostic.
        # Comparing reset sensors with post-forward sensors would confound the
        # drawer intervention with MuJoCo's cached derived quantities.
        env.native.sim.forward()
        initial = env._observation()
        assert np.array_equal(qpos_before_forward, data.qpos)
        assert np.array_equal(velocities, data.qvel)
        forward_delta = float(np.max(np.abs(reset_observation["state"] - initial["state"])))
        original_q = float(data.get_joint_qpos(env.joint))
        data.set_joint_qpos(env.joint, -0.10)
        env.native.sim.forward()
        changed = env._observation()
        assert np.array_equal(initial["state"], changed["state"])
        assert np.array_equal(velocities, data.qvel)
        assert initial["state"].shape == (8,)
        assert env.observation_space.contains(initial) and env.observation_space.contains(changed)
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if "NVIDIA" not in renderer or "llvmpipe" in renderer.lower():
            raise RuntimeError(f"Unverified renderer: {renderer}")
        results = {}
        fig, axes = plt.subplots(2, 2, figsize=(7, 7))
        for row, camera in enumerate(("agentview", "wrist")):
            difference = np.abs(changed[camera].astype(int) - initial[camera].astype(int))
            results[camera] = {"shape": list(initial[camera].shape), "dtype": str(initial[camera].dtype),
                               "changed_pixels": int(np.any(difference, axis=0).sum()),
                               "mean_absolute_channel_difference": float(difference.mean())}
            for col, (label, observation, q) in enumerate((
                    ("initial", initial, original_q), ("intervention", changed, -0.10))):
                frame = observation[camera].transpose(1, 2, 0)
                imageio.imwrite(args.output / f"{camera}_{label}.png", frame)
                axes[row, col].imshow(frame, interpolation="nearest")
                axes[row, col].set_title(f"{camera}; drawer q = {q:.2f} m")
                axes[row, col].axis("off")
        fig.suptitle("Actual 84 x 84 camera inputs; identical robot state")
        fig.tight_layout()
        fig.savefig(args.output / "camera_inputs.png", dpi=160)
        plt.close(fig)
        report = {"task": "open_drawer", "initial_state_id": 30, "reset_seed": 10000,
                  "drawer_q_before": original_q, "drawer_q_after": -0.10,
                  "state8_identical": True, "velocities_identical": True,
                  "forward_on_both_sides": True,
                  "reset_vs_forward_state_max_abs_difference": forward_delta,
                  "robot_state": initial["state"].tolist(), "renderer": renderer,
                  "cameras": results, "fingerprint": fingerprint(),
                  "scope": "Single synthetic drawer intervention; not a policy evaluation or evidence of learning."}
        (args.output / "inputs.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
