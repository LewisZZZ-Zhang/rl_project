"""Two camera/state8 LIBERO environments with progress-difference rewards."""
import math
import gymnasium as gym
import numpy as np
from PIL import Image
import torch
from .assets import TASKS, configure_libero

JOINT = 'wooden_cabinet_1_top_level'
DUMMY = np.array([0.]*6+[-1.], dtype=np.float32)


def progress(q, start, goal):
    """Normalize signed drawer displacement, clamping to the successful boundary."""
    if abs(goal-start) < 1e-6:
        raise ValueError('Degenerate initial-to-goal interval')
    return float(np.clip((q-start)/(goal-start), 0., 1.))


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

    def __init__(self, task, time_cost=.001, alpha=1., horizon=400):
        """Build the official Panda OSC_POSE task; restrict this phase to IDs 0..29."""
        if task not in TASKS or time_cost <= 0 or alpha <= 0:
            raise ValueError('Invalid task/reward settings')
        benchmark = configure_libero()
        from libero.libero.envs import OffScreenRenderEnv
        self.control = OffScreenRenderEnv(bddl_file_name=str(benchmark/'bddl_files/libero_90'/f'{TASKS[task]}.bddl'),
            camera_heights=256, camera_widths=256, robots=['Panda'], controller='OSC_POSE',
            control_freq=20, reward_shaping=False, reward_scale=1., render_gpu_device_id=7)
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

    def reset(self, *, seed=None, options=None):
        """Sample training ID or restore a specified development ID; settle ten steps."""
        super().reset(seed=seed)
        if seed is not None:
            self.control.seed(seed)
        sid=(options or {}).get('initial_state_id')
        self.sid=int(self.np_random.integers(30) if sid is None else sid)
        if self.sid not in range(30):
            raise ValueError('Held-out IDs 30..49 are locked during preliminary validation')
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
        return self._observation(obs),{'initial_state_id':self.sid,'q':self.start,'progress':self.p}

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
        reward=self.alpha*delta-self.time_cost
        self.p=p
        truncated=self.steps>=self.horizon and not success
        self.finished=success or truncated
        info={'is_success':success,'initial_state_id':self.sid,'q':q,'progress':p,'delta_progress':delta,
              'time_penalty':self.time_cost,'native_reward':float(native_reward),'policy_step':self.steps}
        return self._observation(obs),reward,success,truncated,info

    def render(self):
        """Return both policy-input cameras side by side for comparable videos."""
        return np.concatenate([self.last_obs[k].transpose(1,2,0) for k in ('agentview','wrist')],axis=1)

    def close(self):
        """Release this environment's simulator and EGL context."""
        self.control.close()
