"""Legacy handcrafted reward on the same finite-horizon dynamics as VFE PPO."""
from types import SimpleNamespace
import numpy as np
from rl_project.learned_progress_env import FixedHorizonProgressEnv
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.reward_train import GAMMA

class HandcraftedFixedHorizonEnv(FixedHorizonProgressEnv):
    """Allow geometry only in reward computation; policy observations stay unchanged."""
    def __init__(self, horizon=250):
        super().__init__(horizon=horizon)
        self.reward_view=SimpleNamespace(env=self,bowl=self.native.obj_body_id['akita_black_bowl_1'])
        self.previous_potential=None

    def potential(self):
        data=self.native.sim.data
        gap=float(np.linalg.norm(data.body_xpos[self.reward_view.bowl]-data.get_site_xpos('wooden_cabinet_1_top_region')))
        return GraspPoseReward.potential(self.reward_view,{'goal_gap':gap})

    def reset(self, **kwargs):
        observation,info=super().reset(**kwargs)
        self.previous_potential=self.potential()
        return observation,info

    def step(self, action):
        observation,native,terminated,truncated,info=self._advance(action)
        current=0. if terminated else self.potential()
        reward=native+GAMMA*current-self.previous_potential
        self.previous_potential=current
        return observation,float(reward),terminated,truncated,info
