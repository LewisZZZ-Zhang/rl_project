"""Engineering-only checks that diagnostic randomness is reproducible and isolated."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_report_ppo import evaluate


class ToyEnvironment:
    instruction='engineering fixture'

    def __init__(self,*args):pass
    def reset(self,**kwargs):
        self.steps=0
        return {'state':np.zeros(8,np.float32)},{}
    def step(self,action):
        self.steps+=1
        return {'state':np.zeros(8,np.float32)},0.,False,self.steps==2,{'is_success':False}
    def close(self):pass


class ToyModel:
    num_timesteps=0

    def __init__(self):self.policy=self
    def set_training_mode(self,value):pass
    def predict(self,obs,deterministic=True):
        return (np.zeros((1,7),np.float32) if deterministic else torch.randn(1,7).numpy()),None


class IdentityInputs:
    def normalize_obs(self,obs):return obs
    def encode_observations(self,obs,instructions):return obs
    def assert_frozen(self):pass


class StochasticEvaluationTests(unittest.TestCase):
    def test_episode_randomness_reproducible_and_restored(self):
        with tempfile.TemporaryDirectory() as folder, patch('run_report_ppo.ReportNativeEnv',ToyEnvironment):
            model,inputs=ToyModel(),IdentityInputs()
            torch.manual_seed(123);before=torch.get_rng_state().clone()
            cuda_before=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            for name in ['first','second']:
                evaluate(model,inputs,inputs,'engineering',2,Path(folder)/name,[0,1],[],7000,deterministic=False)
                self.assertTrue(torch.equal(before,torch.get_rng_state()))
                for old,new in zip(cuda_before,torch.cuda.get_rng_state_all() if cuda_before else []):
                    self.assertTrue(torch.equal(old,new))
            with np.load(Path(folder)/'first/state0.npz') as a, np.load(Path(folder)/'second/state0.npz') as b, np.load(Path(folder)/'first/state1.npz') as c:
                np.testing.assert_array_equal(a['actions'],b['actions'])
                self.assertFalse(np.array_equal(a['actions'],c['actions']))

    def test_default_remains_deterministic(self):
        with tempfile.TemporaryDirectory() as folder, patch('run_report_ppo.ReportNativeEnv',ToyEnvironment):
            inputs=IdentityInputs()
            data=evaluate(ToyModel(),inputs,inputs,'engineering',2,Path(folder)/'default',[0],[],7000)
            self.assertEqual(data['action_selection'],'deterministic')
            with np.load(Path(folder)/'default/state0.npz') as values:self.assertFalse(values['actions'].any())


if __name__=='__main__':unittest.main()
