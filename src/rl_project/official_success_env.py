"""LIBERO-native success termination, with the existing RL/VFE visual contract."""
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from rl_project.paths import ROOT, SUITE, configure_libero
from rl_project.ladder_env import TASKS
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.reward_train import GAMMA

DUMMY_ACTION=np.array([0.]*6+[-1.],dtype=np.float32)

class OfficialSuccessEnv(Native224LadderEnv):
    def __init__(self,horizon=400,split='train'):
        configure_libero()
        from libero.libero.envs import OffScreenRenderEnv
        benchmark=ROOT/'third_party/LIBERO/libero/libero'
        self.control=OffScreenRenderEnv(
            bddl_file_name=str(benchmark/'bddl_files'/SUITE/(TASKS['place_bowl']+'.bddl')),
            camera_heights=224,camera_widths=224,use_camera_obs=False)
        self.native=self.control.env
        self.control.seed(7)
        self.states=torch.load(benchmark/'init_files'/SUITE/(TASKS['place_bowl']+'.pruned_init'),weights_only=False)
        assert len(self.states)==50 and split in ('train','evaluation')
        self.state_ids=list(range(30 if split=='train' else 50))
        self.horizon=horizon;self.split=split;self.steps=0;self.episode_done=True
        low,high=self.native.action_spec
        self.action_space=gym.spaces.Box(low.astype(np.float32),high.astype(np.float32))
        self.observation_space=gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(0,255,(3,224,224),np.uint8),wrist=gym.spaces.Box(0,255,(3,224,224),np.uint8)))

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        if seed is not None:self.control.seed(seed)
        requested=(options or {}).get('initial_state_id')
        if requested is not None and requested not in self.state_ids:raise ValueError('Invalid initial state')
        self.initial_state_id=int(self.np_random.choice(self.state_ids) if requested is None else requested)
        self.control.reset()
        self.control.set_init_state(self.states[self.initial_state_id])
        for _ in range(10):self.control.step(DUMMY_ACTION)
        self.steps=0;self.episode_done=False
        return self._observation(),{}

    def _advance(self,action):
        if self.episode_done:raise RuntimeError('Reset required after success or timeout')
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Invalid action')
        _,native_reward,done,_=self.control.step(np.clip(action,self.action_space.low,self.action_space.high))
        self.steps+=1
        terminated=bool(done)
        truncated=bool(self.steps>=self.horizon and not terminated)
        self.episode_done=terminated or truncated
        return self._observation(),float(native_reward),terminated,truncated,{'is_success':terminated}

    def step(self,action):
        obs,_,terminated,truncated,info=self._advance(action)
        # VFE supplies reward; the native success bit supplies termination in BOTH arms.
        return obs,0.,terminated,truncated,info

class OfficialHandcraftedEnv(OfficialSuccessEnv):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.reward_view=SimpleNamespace(env=self,bowl=self.native.obj_body_id['akita_black_bowl_1'])
        self.previous_potential=None

    def potential(self):
        data=self.native.sim.data
        gap=float(np.linalg.norm(data.body_xpos[self.reward_view.bowl]-data.get_site_xpos('wooden_cabinet_1_top_region')))
        return GraspPoseReward.potential(self.reward_view,{'goal_gap':gap})

    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        self.reward_view.bowl=self.native.obj_body_id['akita_black_bowl_1']
        self.previous_potential=self.potential()
        return obs,info

    def step(self,action):
        obs,native,terminated,truncated,info=self._advance(action)
        current=0. if terminated else self.potential()
        reward=native+GAMMA*current-self.previous_potential
        self.previous_potential=current
        return obs,float(reward),terminated,truncated,info
