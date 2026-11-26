"""Official LIBERO rewards and termination for the final-report task ladder."""

import gymnasium as gym
import numpy as np
import torch

from rl_project.paths import ROOT, configure_libero
from rl_project.proprio import quaternion_to_axis_angle


TASKS = {
    "T1": ("libero_90", "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"),
    "T2": ("libero_90", "KITCHEN_SCENE6_close_the_microwave"),
    "T3": ("libero_90", "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet"),
    "T4": ("libero_goal", "put_the_bowl_on_the_plate"),
    "T5": ("libero_90", "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"),
}
SPLITS = {"train": range(30), "development": range(30, 40), "heldout": range(40, 50), "official50": range(50)}
DUMMY_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)


def task_spec(task):
    """Use official Task.language and pinned task/initial-state files."""
    configure_libero()
    from libero.libero.benchmark import task_maps

    suite, name = TASKS[task]
    benchmark = ROOT / "third_party/LIBERO/libero/libero"
    return {
        "task": task, "suite": suite, "name": name,
        "instruction": task_maps[suite][name].language,
        "bddl": benchmark / "bddl_files" / suite / (name + ".bddl"),
        "init_states": benchmark / "init_files" / suite / (name + ".pruned_init"),
    }


class ReportNativeEnv(gym.Env):
    """Return only state8 and native224 cameras; never replace the native reward."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, task="T1", split="train", horizon=400):
        """Construct a Panda OSC_POSE task with disjoint initialization splits."""
        if task not in TASKS or split not in SPLITS or horizon < 1:
            raise ValueError("Unknown task/split or invalid horizon")
        self.specification = task_spec(task)
        from libero.libero.envs import OffScreenRenderEnv

        self.task, self.split, self.horizon = task, split, horizon
        self.instruction = self.specification["instruction"]
        self.control = OffScreenRenderEnv(
            bddl_file_name=str(self.specification["bddl"]), robots=["Panda"],
            camera_heights=224, camera_widths=224, use_camera_obs=False,
            controller="OSC_POSE", control_freq=20, reward_shaping=False, reward_scale=1.0,
        )
        self.native = self.control.env
        self.states = torch.load(self.specification["init_states"], weights_only=False)
        if len(self.states) != 50:
            raise ValueError("Expected exactly 50 pinned official initial states")
        self.state_ids = list(SPLITS[split])
        low, high = self.native.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        if self.action_space.shape != (7,):
            raise ValueError("Expected seven EEF delta/gripper actions")
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
            "agentview": gym.spaces.Box(0, 255, (3, 224, 224), np.uint8),
            "wrist": gym.spaces.Box(0, 255, (3, 224, 224), np.uint8),
        })
        self.steps = 0
        self.episode_done = True

    def _observation(self):
        """Read robot proprioception and upright RGB; omit object/goal information."""
        robot = self.native.robots[0]
        data = self.native.sim.data
        wxyz = data.get_body_xquat(robot.robot_model.eef_name)
        state = np.concatenate([
            data.site_xpos[robot.eef_site_id], quaternion_to_axis_angle(wxyz[[1, 2, 3, 0]]),
            data.qpos[robot._ref_gripper_joint_pos_indexes],
        ]).astype(np.float32)
        views = {
            key: self.native.sim.render(width=224, height=224, camera_name=camera)[::-1].transpose(2, 0, 1).copy()
            for key, camera in (("agentview", "agentview"), ("wrist", "robot0_eye_in_hand"))
        }
        return dict(state=state, **views)

    def reset(self, *, seed=None, options=None):
        """Restore an allowed official state and take ten excluded settling actions."""
        super().reset(seed=seed)
        if seed is not None:
            self.control.seed(seed)
        requested = (options or {}).get("initial_state_id")
        if requested is not None and requested not in self.state_ids:
            raise ValueError("Initial state does not belong to the requested split")
        self.initial_state_id = int(self.np_random.choice(self.state_ids) if requested is None else requested)
        self.control.reset()
        for robot in self.native.robots:
            robot.gripper.current_action = np.zeros(2, dtype=np.float64)
        self.control.set_init_state(self.states[self.initial_state_id])
        for _ in range(10):
            self.control.step(DUMMY_ACTION)
        self.steps = 0
        self.episode_done = False
        if self.control.check_success():
            raise RuntimeError("An official starting state is already successful after settling")
        return self._observation(), {"initial_state_id": self.initial_state_id, "is_success": False}

    def step(self, action):
        """Pass through native success reward and stop immediately on official success."""
        if self.episode_done:
            raise RuntimeError("Reset required after success or timeout")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite seven-dimensional action")
        _, reward, native_done, _ = self.control.step(np.clip(action, self.action_space.low, self.action_space.high))
        success = bool(self.control.check_success())
        if bool(native_done) != success or float(reward) != float(success):
            raise RuntimeError("Native reward/done no longer agree with official LIBERO success")
        self.steps += 1
        truncated = self.steps >= self.horizon and not success
        self.episode_done = success or truncated
        info = {"is_success": success, "initial_state_id": self.initial_state_id,
                "native_reward": float(reward), "policy_step": self.steps}
        return self._observation(), float(reward), success, truncated, info

    def close(self):
        """Release MuJoCo/EGL resources."""
        self.control.close()

    def render(self):
        """Return the same native224 agent-view pixels used by the policy."""
        return self._observation()["agentview"].transpose(1, 2, 0)
