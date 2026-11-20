"""Training-only scripted-prefix curriculum; original-state evaluation is separate."""
import json
from pathlib import Path
import time

import numpy as np
from robosuite.utils import transform_utils as transforms
from rl_project.ladder_env import LadderEnv

PREFIXES = (200, 160, 100, 40, 0)
ORIGINAL_PROBABILITY = .2


def curriculum_stage(learner_steps, per_env_budget):
    if per_env_budget <= 0 or learner_steps < 0:
        raise ValueError('Invalid curriculum progress')
    return min(len(PREFIXES)-1, learner_steps*len(PREFIXES)//per_env_budget)


def rotation_error(target, current):
    q=transforms.mat2quat(target@current.T)
    if q[3]<0:
        q=-q
    return transforms.quat2axisangle(q)


class CurriculumLadderEnv(LadderEnv):
    """Execute teacher actions only inside reset; learner step counting stays separate.

    The 250-step physical horizon includes the prefix. Its actions and rewards never
    enter an on-policy rollout, Monitor return, or observation normalization. The
    outer shaping wrapper must initialize its potential after this reset returns.
    All 30 training states remain eligible, including the known scripted failure.
    """
    def __init__(self, per_env_budget, horizon=250, vision=True, render_mode=None, ledger_path=None):
        if horizon!=250 or per_env_budget<=0:
            raise ValueError('Require original physical horizon and positive learner budget')
        super().__init__('place_bowl','train',horizon,vision,render_mode)
        self.per_env_budget=int(per_env_budget)
        self.learner_steps=0
        self.teacher_steps=0
        self.teacher_seconds=0.
        self.reset_count=0
        self.stage=0
        self.prefix_steps=0
        self.curriculum_rng=None
        self.ledger_path=Path(ledger_path) if ledger_path is not None else None
        self.ledger=None
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True,exist_ok=True)
            self.ledger=self.ledger_path.open('x',buffering=1)

    def counters(self):
        return dict(learner_steps=self.learner_steps,teacher_steps=self.teacher_steps,
                    teacher_seconds=self.teacher_seconds,resets=self.reset_count,
                    physical_action_steps=self.learner_steps+self.teacher_steps)

    def _record(self,kind,info):
        if self.ledger is not None:
            self.ledger.write(json.dumps(dict(kind=kind,**self.counters(),**info))+'\n')

    def _metadata(self):
        return dict(curriculum_stage=self.stage,curriculum_prefix_steps=self.prefix_steps,
                    curriculum_original_start=self.prefix_steps==0)

    def _teacher_prefix(self, steps):
        data=self.native.sim.data; robot=self.native.robots[0]
        bowl_id=self.native.obj_body_id['akita_black_bowl_1']
        initial_bowl=data.body_xpos[bowl_id].copy()
        yaw=np.deg2rad(-90)
        rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
        orientation=rz@data.site_xmat[robot.eef_site_id].reshape(3,3).copy()
        grip=initial_bowl+np.array([.04,0,.015])
        hover=grip.copy();hover[2]=initial_bowl[2]+.15
        lift=grip.copy();lift[2]=initial_bowl[2]+.35
        offset=None;transfer_height=None
        vision=self.vision
        self.vision=False  # Skip discarded camera observations; simulator state is unchanged.
        started=time.perf_counter()
        try:
            for step in range(steps):
                eef=data.site_xpos[robot.eef_site_id].copy()
                if step<40:target=hover.copy()
                elif step<100:target=grip.copy()
                elif step<160:target=lift.copy()
                else:
                    bowl=data.body_xpos[bowl_id].copy()
                    region=data.get_site_xpos('wooden_cabinet_1_top_region').copy()
                    if step==160:
                        offset=eef-bowl
                        transfer_height=max(float(bowl[2]),float(region[2]+.08))
                    desired_bowl=region.copy();desired_bowl[2]=transfer_height
                    target=desired_bowl+offset
                action=np.zeros(7,dtype=np.float32)
                action[:3]=np.clip(.5*(target-eef)/.05,-.5,.5)
                error=rotation_error(orientation,data.site_xmat[robot.eef_site_id].reshape(3,3))
                action[3:6]=np.clip(error/.5,-.5,.5)
                action[6]=-1 if step<80 else 1
                _,reward,terminated,truncated,info=super().step(action)
                self.teacher_steps+=1
                if reward!=0 or terminated or truncated:
                    raise RuntimeError('Teacher prefix reached terminal state; do not hide or resample it')
        finally:
            self.vision=vision
            self.teacher_seconds+=time.perf_counter()-started

    def reset(self, *, seed=None, options=None):
        options=dict(options or {})
        forced=options.pop('curriculum_prefix_steps',None)
        if forced is not None and forced not in PREFIXES:
            raise ValueError('Unplanned engineering prefix')
        if seed is not None or self.curriculum_rng is None:
            if seed is None:
                raise ValueError('Seed curriculum RNG on first reset')
            self.curriculum_rng=np.random.default_rng(int(seed)+12345)
        self.stage=curriculum_stage(self.learner_steps,self.per_env_budget)
        self.prefix_steps=(int(forced) if forced is not None else
            (PREFIXES[self.stage] if self.curriculum_rng.random()>=ORIGINAL_PROBABILITY else 0))
        # Base reset validates the training split and clears robot/controller state.
        observation,info=super().reset(seed=seed,options=options)
        self.reset_count+=1
        if self.prefix_steps:
            self._teacher_prefix(self.prefix_steps)
            observation,info=self._observation(),self._info()
        info.update(self._metadata())
        self._record('reset',dict(initial_state_id=self.initial_state_id,
                                 engineering_forced_prefix=forced is not None,**self._metadata()))
        return observation,info

    def step(self,action):
        observation,reward,terminated,truncated,info=super().step(action)
        self.learner_steps+=1
        info.update(self._metadata())
        if terminated or truncated:
            self._record('episode_end',dict(initial_state_id=self.initial_state_id,
                is_success=info['is_success'],terminated=terminated,truncated=truncated,
                policy_episode_steps=self.steps-self.prefix_steps,**self._metadata()))
        return observation,reward,terminated,truncated,info

    def close(self):
        try:
            if self.ledger is not None:
                self._record('close',{})
                self.ledger.close()
                self.ledger=None
        finally:
            super().close()
