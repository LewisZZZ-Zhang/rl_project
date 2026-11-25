"""Shared frozen visual features and signed progress rewards, with fixed terminals."""
import copy
import os
import pickle
import select
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnvWrapper
from rl_project.paths import ROOT
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.shared_rl_vision import SharedRLVision

CHECKPOINT=ROOT/'outputs/vfe_bowl_shared_rl224_bs64_3ep_seed901/latest.pt'


class FixedHorizonProgressEnv(Native224LadderEnv):
    """Discard native reward/done; expose no task-outcome or geometry diagnostics."""
    def __init__(self,horizon=250):
        super().__init__('place_bowl','train',horizon,True)
        self.control.check_success=self._forbidden_outcome

    @staticmethod
    def _forbidden_outcome(*args,**kwargs):raise RuntimeError('Outcome queries are forbidden in training wrapper')

    def _info(self):raise RuntimeError('Privileged task diagnostics are forbidden in training wrapper')

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed)
        self.control.seed(int(self.np_random.integers(0,2**31-1)))
        self._reset_gripper_command();self.control.reset()
        requested=(options or {}).get('initial_state_id')
        if requested is not None and requested not in self.state_ids:raise ValueError('Training initial state required')
        self.initial_state_id=int(self.np_random.choice(self.state_ids) if requested is None else requested)
        # Upstream set_init_state performs an unnecessary check_success call.
        # Preserve its state/observation refresh sequence without that query.
        self.control.set_state(self.states[self.initial_state_id])
        self.native.sim.forward();self.control._post_process()
        self.control._update_observables(force=True);self.native._get_observations()
        for _ in range(5):self.control.step(np.zeros(7,np.float32))
        self.steps=0
        return self._observation(),{}

    def _advance(self,action):
        """Common physics and termination, retaining the simulator reward internally."""
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Invalid action')
        _,native_reward,_,_=self.control.step(np.clip(action,-1,1))
        self.steps+=1
        return self._observation(),float(native_reward),self.steps>=self.horizon,False,{}

    def step(self,action):
        observation,_,terminated,truncated,info=self._advance(action)
        # The VFE branch discards the simulator's internal reward and success signal.
        return observation,0.,terminated,truncated,info


class FrozenVFEClient:
    def __init__(self,log_path):
        request_read,request_write=os.pipe();reply_read,reply_write=os.pipe()
        self.log=Path(log_path).open('wb');self.closed=False
        command=[os.environ['RL_VFE_PYTHON'],str(ROOT/'scripts/vfe_reward_worker.py'),
            '--request-fd',str(request_read),'--reply-fd',str(reply_write),'--checkpoint',str(CHECKPOINT)]
        self.process=subprocess.Popen(command,pass_fds=(request_read,reply_write),stdout=self.log,stderr=subprocess.STDOUT,
            env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
        os.close(request_read);os.close(reply_write)
        self.reader=os.fdopen(reply_read,'rb');self.writer=os.fdopen(request_write,'wb')
        try:
            self.ready=self._read();assert self.ready['ready']
        except BaseException:
            if self.process.poll() is None:self.process.terminate();self.process.wait(timeout=30)
            self.reader.close();self.writer.close();self.log.close();self.closed=True
            raise

    def _read(self):
        if not select.select([self.reader],[],[],120)[0]:raise TimeoutError('Frozen VFE worker did not respond; inspect its log')
        return pickle.load(self.reader)

    def predict(self,tokens,state):
        import torch
        assert tokens.dtype==torch.bfloat16 and state.dtype==np.float32
        pickle.dump(dict(tokens=tokens.contiguous().view(torch.uint16).numpy(),state=state),self.writer,protocol=5);self.writer.flush()
        progress=self._read();assert progress.shape==(len(state),) and np.isfinite(progress).all()
        return progress

    def close(self):
        if self.closed:return None
        self.closed=True
        try:
            pickle.dump(None,self.writer,protocol=5);self.writer.flush();summary=self._read()
            self.process.wait(timeout=30);assert self.process.returncode==0
            return summary
        finally:
            if self.process.poll() is None:self.process.terminate();self.process.wait(timeout=30)
            self.reader.close();self.writer.close();self.log.close()


def progress_transition(previous,current,dones,terminal):
    """The ending episode receives terminal progress; reset progress starts the next."""
    ending=current.copy()
    if set(terminal)!=set(np.flatnonzero(dones)):raise ValueError('Missing terminal progress')
    for index,value in terminal.items():ending[index]=value
    return (ending-previous).astype(np.float32),current.copy(),ending


class SharedProgressVecEnv(VecEnvWrapper):
    def __init__(self,venv,client,use_environment_reward=False,allow_timeouts=False):
        self.allow_timeouts=allow_timeouts
        self.encoder=SharedRLVision();self.client=client
        self.use_environment_reward=use_environment_reward
        if use_environment_reward and client is not None:raise ValueError('Manual branch has no learned scorer')
        spaces={'state':venv.observation_space['state']}
        for key in ['agentview','wrist']:spaces[key]=gym.spaces.Box(-np.inf,np.inf,(3072,),np.float32)
        super().__init__(venv,observation_space=gym.spaces.Dict(spaces))
        self.previous=None;self.episode_start=None;self.returns=np.zeros(self.num_envs,np.float64)
        self.lengths=np.zeros(self.num_envs,np.int64);self.episodes=[];self.maximum_telescope_error=0.;self.transitions=0

    def encode(self,obs):
        images=np.stack([obs['agentview'],obs['wrist']],axis=1);n=len(images)
        tokens,pooled=self.encoder.encode_images(images.reshape(-1,3,224,224))
        progress=(np.zeros(n,np.float32) if self.use_environment_reward else
                  self.client.predict(tokens.reshape(n,2,196,768),obs['state']))
        pooled=pooled.reshape(n,2,3072)
        return dict(state=obs['state'].copy(),agentview=pooled[:,0],wrist=pooled[:,1]),progress

    def reset(self):
        encoded,progress=self.encode(self.venv.reset());self.previous=progress;self.episode_start=progress.copy()
        self.returns[:]=0;self.lengths[:]=0
        return encoded

    def step_wait(self):
        obs,environment_reward,dones,infos=self.venv.step_wait()
        ended=list(np.flatnonzero(dones))
        combined={key:np.concatenate([value,np.stack([infos[i]['terminal_observation'][key] for i in ended])]) if ended else value
                  for key,value in obs.items()}
        encoded,progress=self.encode(combined)
        terminal={i:progress[self.num_envs+j] for j,i in enumerate(ended)}
        reward,new_previous,ending=progress_transition(self.previous,progress[:self.num_envs],dones,terminal)
        if self.use_environment_reward:reward=environment_reward.copy()
        self.previous=new_previous;self.returns+=reward;self.lengths+=1;self.transitions+=self.num_envs
        for j,i in enumerate(ended):
            expected=float(ending[i])-float(self.episode_start[i]);error=abs(self.returns[i]-expected)
            if self.use_environment_reward:error=0.
            if error>1e-5:raise ValueError('Episode reward did not telescope to final-minus-initial progress')
            if infos[i].get('TimeLimit.truncated',False) and not self.allow_timeouts:raise ValueError('Finite-horizon terminal must not bootstrap')
            self.maximum_telescope_error=max(self.maximum_telescope_error,error)
            row=dict(environment=int(i),length=int(self.lengths[i]),initial_progress=float(self.episode_start[i]),
                final_progress=float(ending[i]),signed_return=float(self.returns[i]),telescope_error=error)
            if self.use_environment_reward:
                row=dict(environment=int(i),length=int(self.lengths[i]),reward_kind='handcrafted',signed_return=float(self.returns[i]))
            row.update(success=bool(infos[i].get('is_success',False)),timeout=bool(infos[i].get('TimeLimit.truncated',False)))
            self.episodes.append(row)
            infos[i]['terminal_observation']={key:value[self.num_envs+j].copy() for key,value in encoded.items()}
            self.episode_start[i]=new_previous[i];self.returns[i]=0;self.lengths[i]=0
        return {key:value[:self.num_envs] for key,value in encoded.items()},reward,dones,infos

    def step_async(self,actions):self.venv.step_async(actions)
