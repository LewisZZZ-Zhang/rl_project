"""Actual frozen SFT prefix; subsequent actions directly supplied by RL."""
import bootstrap
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from dataclasses import replace
import numpy as np
import torch
from forcevla_distance.environment import make_distance_env
from forcevla_distance.protocol import scene_family,score_episode

ACTION_SCALE=np.array([.025,.025,.025,.35,.35,.35,1.],np.float32)
GOALS=[5.,7.5,10.,15.,20.]

def image(ob):
    return np.stack([ob['images'][k][::2,::2].transpose(2,0,1) for k in ['distance_front','robot0_eye_in_hand']])

class DirectActionEnv:
    def __init__(self,sft):
        self.sft=sft;self.sim=None;self.rng=np.random.default_rng(42);self.prefix_steps=160
        self.sft_calls=0;self.total_prefix_actions=0;self.total_rl_actions=0

    def reset(self,family=None,goal=None,regime='train'):
        if self.sim is not None:self.sim.close()
        if family is None:family=int(self.rng.integers(40))
        if goal is None:goal=float(self.rng.choice(GOALS))
        self.scene=replace(scene_family(family,regime=regime),target_distance_cm=goal)
        self.sim=make_distance_env(self.scene,render=True)
        self.ob=self.sim.observe();self.initial=self.ob['state'].copy();self.history=[self.ob,self.ob]
        self.time=[self.ob['time_s']];self.positions=[self.sim.truth()['block_position'].copy()];self.trace=[];self.t=0
        sftdevice=next(self.sft.parameters()).device
        self.generator=torch.Generator(device=sftdevice).manual_seed(42000+family*100+int(goal*4))
        self.last_sft_progress=None
        self.phase='sft' if self.prefix_steps>0 else 'rl'
        if getattr(self,'frame_callback',None):self.frame_callback(self.ob,0,self.phase)
        while self.t<self.prefix_steps:
            rgb,eef,initial,g,clock=self.observation()
            with torch.no_grad():chunk=self.sft.act(torch.tensor(rgb[None],device=sftdevice),torch.tensor(eef[None],device=sftdevice),torch.tensor(initial[None],device=sftdevice),torch.tensor([g],device=sftdevice),self.generator)[0,:4].cpu().numpy()
            self.sft_calls+=1
            for physical in chunk:
                if self.t>=self.prefix_steps:break
                self.execute(physical,'sft')
            if getattr(self,'sft_handoff_ready',None) and self.sft_handoff_ready(self.observation()):break
        self.phase='rl';self.calls_at_handoff=self.sft_calls
        p=self.sim.truth()['block_position']
        self.handoff=dict(family=family,goal=goal,prefix_steps=self.t,sft_calls=self.sft_calls,
            learned_handoff_progress=self.last_sft_progress,max_sft_controls=self.prefix_steps,
            object_shift_m=float(np.linalg.norm(p-self.positions[0])),eef_travel_m=float(np.linalg.norm(self.ob['state'][:3]-self.initial[:3])))
        self.previous_error=self.error()
        return self.observation()

    def observation(self):
        # The action policy receives no force, object truth, teacher action,
        # candidate action, denoising latent, or diffusion output.
        return (np.stack([image(o) for o in self.history]),np.stack([o['state'] for o in self.history]),
                self.initial.copy(),np.float32(self.scene.target_distance_cm),np.float32(self.t/200.))

    def error(self):
        distance=(self.positions[-1]-self.positions[0])@self.scene.axis
        return float(abs(distance-self.scene.distance_m))

    def execute(self,physical,phase):
        action=np.clip(np.asarray(physical,np.float32),-ACTION_SCALE,ACTION_SCALE)
        assert action.shape==(7,) and np.isfinite(action).all()
        self.ob=self.sim.step(action);self.history=[self.history[-1],self.ob];self.t+=1
        self.time.append(self.ob['time_s']);self.positions.append(self.sim.truth()['block_position'].copy())
        self.trace.append(dict(step=self.t,phase=phase,action=action.tolist(),eef=self.ob['state'].tolist()))
        if getattr(self,'frame_callback',None):self.frame_callback(self.ob,self.t,phase)
        if phase=='sft':self.total_prefix_actions+=1
        else:self.total_rl_actions+=1

    def step(self,normalized_action):
        assert self.phase=='rl'
        action=np.asarray(normalized_action,np.float32)
        assert action.shape==(7,) and np.isfinite(action).all() and np.max(abs(action))<=1.00001
        self.execute(action*ACTION_SCALE,'rl')
        assert self.sft_calls==self.calls_at_handoff,'Diffusion called after RL handoff'
        error=self.error()
        # Simulator truth supplies reward only; native success scoring unchanged.
        delta=self.positions[-1]-self.positions[0]
        along=float(delta@self.scene.axis)
        lateral=float(np.linalg.norm(delta[:2]-along*self.scene.axis[:2]))
        # Dense task reward encourages reaching AND staying at the requested
        # location. Simulator truth is reward-only, never actor/progress input.
        reward=100.*(self.previous_error-error)-.1*(error/.01)-.05*(lateral/.01)
        self.previous_error=error
        done=self.t>=200;metric=None
        if done:
            metric=score_episode(self.scene,self.time,self.positions,initial_position=self.positions[0])
            reward+=5.*float(metric['success_1cm'])-(0. if metric['supported'] else 5.)
        return self.observation(),float(reward),done,metric

    def close(self):
        if self.sim is not None:self.sim.close();self.sim=None
