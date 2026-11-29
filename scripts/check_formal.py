"""Exercise formal50 plumbing using disposable short-horizon engineering fixtures."""
import json
from pathlib import Path
import pickle
import torch
from stable_baselines3 import PPO
from ppo_report.assets import ROOT
from ppo_report.formal import file_sha256,validate_config
from ppo_report.run import evaluate,write,RecordedPPO,policy_hash
from ppo_report.vision import FrozenResNet,policy_kwargs
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import gymnasium as gym
import numpy as np


class FeatureFixture(gym.Env):
    """Fast deterministic features for verifying optimizer logging, not robot capability."""
    def __init__(self):
        """Match the production policy's feature and action dimensions."""
        self.observation_space=gym.spaces.Dict({k:gym.spaces.Box(-np.inf,np.inf,(n,),np.float32) for k,n in [('state',8),('agent_features',2048),('wrist_features',2048)]})
        self.action_space=gym.spaces.Box(-1.,1.,(7,),np.float32)
    def reset(self,*,seed=None,options=None):
        """Reset the tiny fixture while obeying Gymnasium seeding semantics."""
        super().reset(seed=seed);self.steps=0
        return {k:np.zeros(v.shape,np.float32) for k,v in self.observation_space.spaces.items()},{}
    def step(self,action):
        """Generate finite action-dependent returns with explicit timeout."""
        self.steps+=1
        obs={k:np.full(v.shape,.01*self.steps,np.float32) for k,v in self.observation_space.spaces.items()}
        return obs,float(-np.square(action).mean()),False,self.steps==4,{}


def main():
    """Test every clip, paired initialization and both full50 evaluation loops."""
    torch.set_num_threads(1);root=ROOT/'.runtime/formal_engineering';root.mkdir(exist_ok=False)
    hashes=[]
    for clip in [.1,.2,.3]:
        env=DummyVecEnv([FeatureFixture]);model=RecordedPPO('MultiInputPolicy',env,seed=2201,device='cpu',policy_kwargs=policy_kwargs(),n_steps=8,batch_size=4,n_epochs=2,clip_range=clip)
        hashes.append(policy_hash(model));folder=root/str(clip);folder.mkdir()
        model.set_logger(configure(str(folder),['csv']));model.diagnostics_path=str(folder/'optimizer.jsonl')
        model.learn(8);model.learn(8,reset_num_timesteps=False)
        rows=[json.loads(x) for x in Path(model.diagnostics_path).read_text().splitlines()]
        assert [x['steps'] for x in rows]==[8,16]
        assert all(x['metrics']['train/clip_range']==clip for x in rows)
        model.save(folder/'model.zip');loaded=PPO.load(folder/'model.zip',device='cpu');assert policy_hash(loaded)==policy_hash(model)
        env.close()
    assert len(set(hashes))==1
    encoder=FrozenResNet();reports=[]
    model=PPO.load(ROOT/'outputs/resource512_v1/step8192/model.zip',device='cuda')
    with (ROOT/'outputs/resource512_v1/step8192/normalization.pkl').open('rb') as stream:norm=pickle.load(stream)
    norm.training=False
    for task in ['close','open']:
        config=json.loads((ROOT/f'configs/formal/c_{task}_seed2201.json').read_text());validate_config(config,ROOT)
        config['horizon']=2 # Engineering-only fixture, never published as a research score.
        result=evaluate(model,norm,encoder,config,root/f'{task}_horizon2')
        assert result['complete'] and result['completed_episodes']==50
        assert result['groups']['train']['episodes']==30 and result['groups']['heldout']['episodes']==20
        assert result['frozen_policy_verified'] and result['frozen_normalization_verified']
        reports.append(dict(task=task,episodes=50,scope='engineering plumbing only; horizon2; disposable fixture weights; not task performance'))
    write(ROOT/'.runtime/formal_check.json',dict(passed=True,protocol_sha256=file_sha256(ROOT/'configs/formal/protocol.json'),paired_initial_hash=hashes[0],optimizer_final_update_logged=True,formal50_checks=reports))
    print('Formal engineering checks passed; no research performance inferred')


if __name__=='__main__':main()
