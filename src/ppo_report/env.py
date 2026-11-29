"""Two camera/state8 LIBERO environments with progress-difference rewards."""
import math
import os
import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from .assets import TASKS, configure_libero

JOINT = 'wooden_cabinet_1_top_level'
HANDLE_LOCAL = np.array([-.00278, -.10161, .18393])
HANDLE_SIZE = np.array([.00770, .00817, .04445])
DUMMY = np.array([0.]*6+[-1.], dtype=np.float32)


def progress(q, start, goal):
    """Normalize signed drawer displacement, clamping to the successful boundary."""
    if abs(goal-start) < 1e-6:
        raise ValueError('Degenerate initial-to-goal interval')
    return float(np.clip((q-start)/(goal-start), 0., 1.))


def proximity(distance, scale=.10):
    """Bounded distance potential with useful sensitivity beyond the handle."""
    if distance < 0 or scale <= 0 or not np.isfinite(distance):
        raise ValueError('Invalid handle distance/scale')
    return float(1. / (1. + distance / scale))


def potential_reward(previous, current, beta, gamma, terminated=False):
    """Absorbing success uses zero potential; timeout retains bootstrap potential."""
    return float(beta * (gamma * (0. if terminated else current) - previous))


def axis_angle(quaternion):
    """Convert the official xyzw EEF quaternion with OpenPI's convention."""
    q = np.asarray(quaternion, dtype=np.float64)
    w = float(np.clip(q[3], -1., 1.))
    denom = math.sqrt(1.-w*w)
    return np.zeros(3) if math.isclose(denom, 0.) else q[:3]*2.*math.acos(w)/denom


def image_input(rgb):
    """Rotate official camera observations 180 degrees, then square PIL bilinear resize.

    Both source and target are square, so OpenPI resize_with_pad has zero padding.
    No ImageNet center crop is applied. ResNet channel normalization happens later.
    """
    if rgb.shape != (256,256,3) or rgb.dtype != np.uint8:
        raise ValueError('Expected native 256x256 uint8 RGB')
    rotated = np.ascontiguousarray(rgb[::-1,::-1])
    return np.asarray(Image.fromarray(rotated).resize((224,224), Image.Resampling.BILINEAR)).transpose(2,0,1).copy()


class DrawerEnv(gym.Env):
    """Keep privileged joint position in reward/info only, never in observations."""
    metadata = {'render_modes':['rgb_array'], 'render_fps':20}

    def __init__(self, task, time_cost=.001, alpha=1., horizon=400, reach_beta=0., reach_scale=.10, shaping_gamma=.99, evaluation=False):
        """Build the official task; random training resets always remain within IDs 0..29."""
        if task not in TASKS or time_cost <= 0 or alpha <= 0:
            raise ValueError('Invalid task/reward settings')
        if reach_beta < 0 or reach_scale <= 0 or not 0 < shaping_gamma <= 1:
            raise ValueError('Invalid reach shaping settings')
        self.reach_beta, self.reach_scale, self.shaping_gamma = reach_beta, reach_scale, shaping_gamma
        self.evaluation = evaluation
        benchmark = configure_libero()
        from libero.libero.envs import OffScreenRenderEnv
        self.control = OffScreenRenderEnv(bddl_file_name=str(benchmark/'bddl_files/libero_90'/f'{TASKS[task]}.bddl'),
            camera_heights=256, camera_widths=256, robots=['Panda'], controller='OSC_POSE',
            control_freq=20, reward_shaping=False, reward_scale=1., render_gpu_device_id=int(os.environ.get('RL_PHYSICAL_GPU','7')))
        self.native = self.control.env
        self.states = torch.load(benchmark/'init_files/libero_90'/f'{TASKS[task]}.pruned_init',weights_only=False)
        if len(self.states) != 50:
            raise ValueError('Expected official50 initial states')
        self.task, self.time_cost, self.alpha, self.horizon = task,time_cost,alpha,horizon
        self.goal = 0. if task=='close' else -.14
        low,high = self.native.action_spec
        self.action_space = gym.spaces.Box(low.astype(np.float32),high.astype(np.float32))
        assert self.action_space.shape==(7,)
        self.observation_space = gym.spaces.Dict({'state':gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            'agentview':gym.spaces.Box(0,255,(3,224,224),np.uint8),
            'wrist':gym.spaces.Box(0,255,(3,224,224),np.uint8)})
        self.finished=True
        self.last_obs=None

    def _observation(self, obs):
        """Use only official robot proprioception and identical camera preprocessing."""
        state=np.concatenate([obs['robot0_eef_pos'],axis_angle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
        if state.shape!=(8,) or not np.isfinite(state).all():
            raise ValueError('Invalid proprioception')
        self.last_obs={'state':state,'agentview':image_input(obs['agentview_image']),
                       'wrist':image_input(obs['robot0_eye_in_hand_image'])}
        return self.last_obs

    def _resolve_handle(self):
        """Identify the pinned top-handle collision bar, not the drawer region."""
        model=self.native.sim.model
        body=model.body_name2id('wooden_cabinet_1_cabinet_top')
        ids=[i for i in range(model.ngeom) if model.geom_bodyid[i]==body
             and int(model.geom_type[i])==6
             and np.allclose(model.geom_pos[i],HANDLE_LOCAL,atol=1e-7)
             and np.allclose(model.geom_size[i],HANDLE_SIZE,atol=1e-7)]
        if len(ids)!=1:
            raise RuntimeError('Pinned top-handle geometry does not match')
        self.handle_geom=ids[0]
        self.grip_site=model.site_name2id(self.native.robots[0].gripper.important_sites['grip_site'])

    def _handle_distance(self):
        """Both points follow their current simulated world transforms."""
        data=self.native.sim.data
        return float(np.linalg.norm(data.site_xpos[self.grip_site]-data.geom_xpos[self.handle_geom]))

    def reset(self, *, seed=None, options=None):
        """Sample training ID or restore a specified development ID; settle ten steps."""
        super().reset(seed=seed)
        if seed is not None:
            self.control.seed(seed)
        sid=(options or {}).get('initial_state_id')
        self.sid=int(self.np_random.integers(30) if sid is None else sid)
        if self.sid not in range(50 if self.evaluation else 30):
            raise ValueError('IDs 30..49 require an explicitly enabled evaluation environment')
        self.control.reset()
        obs=self.control.set_init_state(self.states[self.sid])
        for _ in range(10):
            obs,_,_,_=self.control.step(DUMMY)
        self.start=float(self.native.sim.data.get_joint_qpos(JOINT))
        if self.control.check_success():
            raise RuntimeError('Initial state is already successful')
        self.p=progress(self.start,self.start,self.goal)
        self.steps=0
        self.finished=False
        info={'initial_state_id':self.sid,'q':self.start,'progress':self.p}
        self.reach_phi=0.
        if self.reach_beta:
            self._resolve_handle()
            distance=self._handle_distance()
            self.min_reach_distance=distance
            self.reach_phi=proximity(distance,self.reach_scale)
            info.update(reach_distance=distance,reach_potential=self.reach_phi)
        return self._observation(obs),info

    def step(self, action):
        """Apply one EEF delta action; distinguish native success from timeout."""
        if self.finished:
            raise RuntimeError('Reset required after termination or truncation')
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(7,) or not np.isfinite(action).all():
            raise ValueError('Expected finite seven-dimensional action')
        obs,native_reward,done,_=self.control.step(np.clip(action,self.action_space.low,self.action_space.high))
        success=bool(self.control.check_success())
        if bool(done)!=success or float(native_reward)!=float(success):
            raise RuntimeError('Native LIBERO termination/reward contract changed')
        self.steps+=1
        q=float(self.native.sim.data.get_joint_qpos(JOINT))
        p=progress(q,self.start,self.goal)
        delta=p-self.p
        base_reward=self.alpha*delta-self.time_cost
        reach_reward=0.
        reach_info={}
        if self.reach_beta:
            distance=self._handle_distance()
            phi=proximity(distance,self.reach_scale)
            reach_reward=potential_reward(self.reach_phi,phi,self.reach_beta,self.shaping_gamma,success)
            self.min_reach_distance=min(self.min_reach_distance,distance)
            reach_info=dict(reach_distance=distance,min_reach_distance=self.min_reach_distance,
                reach_potential=phi,shaping_next_potential=0. if success else phi)
            self.reach_phi=phi
        reward=base_reward+reach_reward
        self.p=p
        truncated=self.steps>=self.horizon and not success
        self.finished=success or truncated
        info={'is_success':success,'initial_state_id':self.sid,'q':q,'progress':p,'delta_progress':delta,
              'time_penalty':self.time_cost,'native_reward':float(native_reward),'policy_step':self.steps,
              'base_reward':base_reward,'reach_reward':reach_reward,**reach_info}
        return self._observation(obs),reward,success,truncated,info

    def render(self):
        """Return both policy-input cameras side by side for comparable videos."""
        return np.concatenate([self.last_obs[k].transpose(1,2,0) for k in ('agentview','wrist')],axis=1)

    def close(self):
        """Release this environment's simulator and EGL context."""
        self.control.close()
