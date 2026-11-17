"""Exploratory bowl placement task; keep the frozen drawer implementation intact."""

import gymnasium as gym
import numpy as np

from rl_project.env import DrawerEnv
from rl_project.paths import ROOT, SUITE, configure_libero

TASK = "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet"


class BowlEnv(DrawerEnv):
    """Use the v2 state/reset protocol with LIBERO's original bowl-in-drawer goal.

    Observation ordering and size match the drawer baseline: 87 privileged
    state values. Bowl pose is already present in qpos/qvel. Progress metrics
    are diagnostics only and never contribute to reward.
    """

    def __init__(self, split="train", horizon=250, render_mode=None):
        """Load task-specific initial states, excluding the reserved test split."""
        if split not in ("train", "validation"):
            raise ValueError("Exploratory bowl pilots only permit train/validation")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Unsupported rendering mode")
        configure_libero()
        from libero.libero.envs.env_wrapper import ControlEnv
        import torch

        self.protocol = "v2"
        self.render_mode = render_mode
        benchmark = ROOT / "third_party/LIBERO/libero/libero"
        self.control = ControlEnv(
            bddl_file_name=str(benchmark / "bddl_files" / SUITE / f"{TASK}.bddl"),
            robots=["Panda"], use_camera_obs=False, has_renderer=False,
            has_offscreen_renderer=render_mode == "rgb_array", hard_reset=False,
            horizon=horizon, control_freq=20, ignore_done=True,
        )
        self.native = self.control.env
        self._reset_gripper_command()
        # Trusted initial-state asset from the same pinned upstream checkout.
        self.states = torch.load(benchmark / "init_files" / SUITE / f"{TASK}.pruned_init",
                                 weights_only=False)
        if len(self.states) != 50:
            raise ValueError("Pilot protocol expects 50 official initial states")
        self.state_ids = list(range(30) if split == "train" else range(30, 40))
        self.split, self.horizon, self.steps = split, horizon, 0
        self.joint = "wooden_cabinet_1_top_level"
        self.site = "wooden_cabinet_1_top_region"
        self.bowl_name = "akita_black_bowl_1"
        self._initial_bowl_z = None
        self._max_lift = 0.0
        self._ever_grasped = False
        self._min_target_distance = float("inf")
        low, high = self.native.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32), high.astype(np.float32))
        self.native.reset()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=self._observation().shape, dtype=np.float32)
        if self.observation_space.shape != (87,):
            raise ValueError("Unexpected bowl observation dimension")

    def reset(self, *, seed=None, options=None):
        """Clear episode diagnostics before applying the inherited v2 reset."""
        self._initial_bowl_z = None
        self._max_lift = 0.0
        self._ever_grasped = False
        self._min_target_distance = float("inf")
        return super().reset(seed=seed, options=options)

    def _info(self):
        """Measure placement, two-finger grasp, and lift without shaping reward."""
        data = self.native.sim.data
        bowl = data.body_xpos[self.native.obj_body_id[self.bowl_name]]
        target = data.get_site_xpos(self.site)
        eef = data.site_xpos[self.native.robots[0].eef_site_id]
        if self._initial_bowl_z is None:
            self._initial_bowl_z = float(bowl[2])
        lift = float(bowl[2] - self._initial_bowl_z)
        grasped = bool(self.native._check_grasp(
            self.native.robots[0].gripper, self.native.objects_dict[self.bowl_name]))
        distance = float(np.linalg.norm(bowl - target))
        self._max_lift = max(self._max_lift, lift)
        self._ever_grasped = self._ever_grasped or grasped
        self._min_target_distance = min(self._min_target_distance, distance)
        return {
            "is_success": bool(self.control.check_success()),
            "initial_state_id": self.initial_state_id,
            "bowl_target_distance": distance,
            "eef_bowl_distance": float(np.linalg.norm(eef - bowl)),
            "bowl_lift": lift, "max_bowl_lift": self._max_lift,
            "grasped": grasped, "ever_grasped": self._ever_grasped,
            "min_bowl_target_distance": self._min_target_distance,
            "drawer_qpos": float(data.get_joint_qpos(self.joint)),
        }
