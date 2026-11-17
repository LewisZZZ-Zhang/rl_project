"""Task ladder with eight robot sensors and optional RGB observations."""

import gymnasium as gym
import numpy as np

from rl_project.env import DrawerEnv
from rl_project.paths import ROOT, SUITE, configure_libero
from rl_project.proprio import ProprioObservation

TASKS = {
    "close_microwave": "KITCHEN_SCENE6_close_the_microwave",
    "open_drawer": "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet",
    "place_bowl": "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
}


class LadderEnv(DrawerEnv):
    """Reuse the audited v2 reset/step; never expose object state to the policy."""

    def __init__(self, task, split="train", horizon=250, vision=False, render_mode=None):
        if task not in TASKS or split not in ("train", "validation"):
            raise ValueError("Unknown task or reserved split")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Unsupported render mode")
        configure_libero()
        from libero.libero.envs.env_wrapper import ControlEnv
        import torch

        self.task, self.vision = task, vision
        self.protocol, self.render_mode = "v2", render_mode
        benchmark = ROOT / "third_party/LIBERO/libero/libero"
        self.control = ControlEnv(
            bddl_file_name=str(benchmark / "bddl_files" / SUITE / f"{TASKS[task]}.bddl"),
            robots=["Panda"], use_camera_obs=False, has_renderer=False,
            has_offscreen_renderer=vision or render_mode == "rgb_array",
            hard_reset=False, horizon=horizon, control_freq=20, ignore_done=True,
        )
        self.native = self.control.env
        self._reset_gripper_command()
        self.states = torch.load(benchmark / "init_files" / SUITE / f"{TASKS[task]}.pruned_init",
                                 weights_only=False)
        if len(self.states) != 50:
            raise ValueError("Expected 50 official states")
        self.state_ids = list(range(30) if split == "train" else range(30, 40))
        self.split, self.horizon, self.steps = split, horizon, 0
        self.joint = ("microwave_1_microjoint" if task == "close_microwave"
                      else "wooden_cabinet_1_top_level")
        low, high = self.native.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        robot_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.observation_space = (gym.spaces.Dict({
            "state": robot_space,
            "agentview": gym.spaces.Box(0, 255, shape=(3, 84, 84), dtype=np.uint8),
            "wrist": gym.spaces.Box(0, 255, shape=(3, 84, 84), dtype=np.uint8),
        }) if vision else robot_space)

    def _observation(self):
        state = ProprioObservation.observation(self, None)
        if not self.vision:
            return state
        images = {key: self.native.sim.render(width=84, height=84, camera_name=camera)
                  [::-1].transpose(2, 0, 1).copy()
                  for key, camera in (("agentview", "agentview"), ("wrist", "robot0_eye_in_hand"))}
        return {"state": state, **images}

    def _info(self):
        data = self.native.sim.data
        qpos = float(data.get_joint_qpos(self.joint))
        if self.task == "close_microwave":
            gap, unit = max(0.0, -0.005 - qpos), "rad"
        elif self.task == "open_drawer":
            gap, unit = max(0.0, qpos + 0.14), "m"
        else:
            bowl = data.body_xpos[self.native.obj_body_id["akita_black_bowl_1"]]
            gap = float(np.linalg.norm(bowl - data.get_site_xpos("wooden_cabinet_1_top_region")))
            unit = "m_to_region_center"
        return {"is_success": bool(self.control.check_success()),
                "initial_state_id": self.initial_state_id, "joint_qpos": qpos,
                "goal_gap": gap, "goal_gap_unit": unit}
