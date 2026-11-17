"""Gymnasium adapter for the fixed LIBERO drawer-closing task."""

import gymnasium as gym
import numpy as np

from rl_project.paths import ROOT, SUITE, TASK, configure_libero


class DrawerEnv(gym.Env):
    """State-observation task with held-out initial states and sparse reward.

    The policy sees simulator qpos/qvel, end-effector position, and drawer-site
    position. Success ends the episode; horizon exhaustion is a truncation.
    No demonstration actions or trained weights are used.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, split="train", horizon=250, render_mode=None, protocol="v2"):
        """Load the fixed task and reserve disjoint official initial states."""
        task_file = configure_libero()
        from libero.libero.envs.env_wrapper import ControlEnv
        import torch

        if protocol not in ("v1", "v2"):
            raise ValueError(f"Unknown environment protocol: {protocol}")
        self.protocol = protocol
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.render_mode = render_mode
        self.control = ControlEnv(
            bddl_file_name=str(task_file), robots=["Panda"],
            use_camera_obs=False, has_renderer=False,
            has_offscreen_renderer=render_mode == "rgb_array", hard_reset=False,
            horizon=horizon, control_freq=20, ignore_done=True,
        )
        self.native = self.control.env
        if self.protocol == "v2":
            self._reset_gripper_command()
        initial_file = ROOT / "third_party/LIBERO/libero/libero/init_files" / SUITE / f"{TASK}.pruned_init"
        # This pickle is part of the pinned, trusted upstream source checkout.
        states = torch.load(initial_file, weights_only=False)
        count = len(states)
        if count < 10:
            raise ValueError(f"Insufficient official initial states: {count}")
        train_end, val_end = int(count * 0.6), int(count * 0.8)
        splits = {"train": range(train_end), "validation": range(train_end, val_end), "test": range(val_end, count)}
        if split not in splits:
            raise ValueError(f"Unknown split: {split}")
        self.states = states
        self.state_ids = list(splits[split])
        self.split = split
        self.horizon = horizon
        self.steps = 0
        self.joint = "wooden_cabinet_1_top_level"
        self.site = "wooden_cabinet_1_top_region"
        low, high = self.native.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        self.native.reset()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=self._observation().shape, dtype=np.float32)

    def _observation(self):
        """Return privileged simulator state without images or hidden resets."""
        data = self.native.sim.data
        eef = data.site_xpos[self.native.robots[0].eef_site_id]
        drawer = data.get_site_xpos(self.site)
        parts = [data.qpos, data.qvel, eef, drawer, drawer - eef]
        if self.protocol == "v2":
            parts.append(self.native.robots[0].gripper.current_action)
        return np.concatenate(parts).astype(np.float32)

    def _reset_gripper_command(self):
        """Clear Panda's persistent two-finger command accumulator each episode."""
        for robot in self.native.robots:
            robot.gripper.current_action = np.zeros(2, dtype=np.float64)

    def _info(self):
        """Expose the original success predicate and task progress metrics."""
        data = self.native.sim.data
        qpos = float(data.get_joint_qpos(self.joint))
        eef = data.site_xpos[self.native.robots[0].eef_site_id]
        return {
            "is_success": bool(self.control.check_success()),
            "drawer_qpos": qpos,
            "closure_distance": max(0.0, -qpos),
            "eef_drawer_distance": float(np.linalg.norm(data.get_site_xpos(self.site) - eef)),
            "initial_state_id": self.initial_state_id,
        }

    def reset(self, *, seed=None, options=None):
        """Restore a selected state within this split; seed sampling locally."""
        super().reset(seed=seed)
        self.control.seed(int(self.np_random.integers(0, 2**31 - 1)))
        if self.protocol == "v2":
            self._reset_gripper_command()
        self.control.reset()
        requested = (options or {}).get("initial_state_id")
        if requested is not None and requested not in self.state_ids:
            raise ValueError("Initial state is not in this environment's split")
        self.initial_state_id = int(self.np_random.choice(self.state_ids) if requested is None else requested)
        self.control.set_init_state(self.states[self.initial_state_id])
        # Match the common LIBERO settling convention; exclude these from return.
        for _ in range(5):
            self.control.step(np.zeros(self.action_space.shape))
        self.steps = 0
        info = self._info()
        if info["is_success"]:
            raise RuntimeError("Initial state is already successful after settling")
        return self._observation(), info

    def step(self, action):
        """Advance physics and preserve sparse reward and timeout semantics."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Invalid action shape or non-finite action")
        _, reward, _, _ = self.control.step(np.clip(action, self.action_space.low, self.action_space.high))
        self.steps += 1
        info = self._info()
        terminated = info["is_success"]
        truncated = self.steps >= self.horizon and not terminated
        return self._observation(), float(reward), terminated, truncated, info

    def close(self):
        """Release simulator resources."""
        self.control.close()

    def render(self):
        """Render an upright agent-view frame for evaluation only."""
        if self.render_mode != "rgb_array":
            raise RuntimeError("Construct with render_mode='rgb_array' to render")
        return self.native.sim.render(width=640, height=480, camera_name="agentview")[::-1].copy()
