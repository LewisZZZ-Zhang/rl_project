import copy
import json
import sys
from types import SimpleNamespace
import unittest

from rl_project.squashed_gsde import EXPERIMENT, SETTINGS, exploration_parameters, refresh_replay_noise
from rl_project.squashed_gsde_train import check_protocol
from rl_project.paths import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
from compare_kl_experiment import check_pair


class SquashedGsdeProtocolTests(unittest.TestCase):
    def setUp(self):
        self.control = json.loads((ROOT/'configs/native-5090/gsde/formal.json').read_text())
        self.treatment = copy.deepcopy(self.control)
        self.treatment.update(experiment=EXPERIMENT,exploration=dict(SETTINGS),
                              ppo_parameters=exploration_parameters(self.control['ppo_parameters']))

    def test_only_declared_package(self):
        before = copy.deepcopy(self.control)
        check_protocol(self.control,self.treatment)
        self.assertEqual(before,self.control)
        for key,value in [('reward','original_sparse'),('steps',200704),('seeds',[1,2,3])]:
            wrong = copy.deepcopy(self.treatment);wrong[key]=value
            with self.assertRaises(ValueError):check_protocol(self.control,wrong)
        for key,value in [('target_kl',None),('learning_rate',.001),('sde_sample_freq',1)]:
            wrong=copy.deepcopy(self.treatment);wrong['ppo_parameters'][key]=value
            with self.assertRaises(ValueError):check_protocol(self.control,wrong)
        wrong=copy.deepcopy(self.treatment);wrong['ppo_parameters']['policy_kwargs']['squash_output']=False
        with self.assertRaises(ValueError):check_protocol(self.control,wrong)
        wrong=copy.deepcopy(self.treatment);wrong['exploration']['log_std_init']=-2.
        with self.assertRaises(ValueError):check_protocol(self.control,wrong)

    def test_engineering_changes_are_explicit(self):
        self.treatment.update(phase='engineering',seeds=[997,998,999],steps=2048,
                              horizon=8,eval_every=1024,retained_steps=[1024],engineering_smoke=True)
        check_protocol(self.control,self.treatment,True)
        with self.assertRaises(ValueError):check_protocol(self.control,self.treatment)

    def test_comparison_requires_paired_states_and_tanh_only(self):
        a={s:dict(ppo=dict(self.control['ppo_parameters'],seed=s),final={30:0,31:0})
           for s in self.control['seeds']}
        b={s:dict(ppo=exploration_parameters(r['ppo']),final=dict(r['final'])) for s,r in a.items()}
        check_pair(self.control,self.treatment,a,b)
        wrong=copy.deepcopy(b);wrong[701]['final']={30:0,32:0}
        with self.assertRaises(ValueError):check_pair(self.control,self.treatment,a,wrong)
        wrong=copy.deepcopy(b);wrong[701]['ppo']['policy_kwargs']['log_std_init']=-2.
        with self.assertRaises(ValueError):check_pair(self.control,self.treatment,a,wrong)
        wrong=copy.deepcopy(b);wrong.pop(703)
        with self.assertRaises(ValueError):check_pair(self.control,self.treatment,a,wrong)

    def test_sampled_replay_refresh_and_deterministic_no_rng(self):
        calls=[]
        model=SimpleNamespace(use_sde=True,sde_sample_freq=8,
                              policy=SimpleNamespace(reset_noise=lambda n:calls.append(n)))
        for step in range(24):refresh_replay_noise(model,step,True)
        self.assertEqual(calls,[1,1,1])
        calls.clear()
        for step in range(24):refresh_replay_noise(model,step,False)
        self.assertEqual(calls,[])
        model.sde_sample_freq=1
        with self.assertRaises(ValueError):refresh_replay_noise(model,0,True)


if __name__ == '__main__':
    unittest.main()
