"""Reject reward comparisons that also alter PPO, inputs, budgets or held-out states."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_kl_experiment import check_pair
from rl_project.grasp_pose_train import check_protocol, EXPERIMENT, REWARD, pose_spec
from rl_project.paths import ROOT


class RewardProtocolTest(unittest.TestCase):
    def setUp(self):
        self.a = json.loads((ROOT / 'configs/native-5090/grasp-clearance/formal.json').read_text())
        self.b = dict(copy.deepcopy(self.a), experiment=EXPERIMENT, reward=REWARD, grasp_pose=pose_spec())
        self.controls = {s: dict(ppo=dict(self.a['ppo_parameters'], seed=s),
                                final={i: 0 for i in range(30, 40)}) for s in self.a['seeds']}
        self.treatments = copy.deepcopy(self.controls)

    def test_reward_only_and_explicit_smoke_accepted(self):
        check_pair(self.a, self.b, self.controls, self.treatments)
        smoke = dict(self.b, phase='engineering', seeds=[997,998,999], steps=2048,
                     horizon=8, eval_every=1024, retained_steps=[1024], engineering_smoke=True)
        check_protocol(self.a, smoke, smoke=True)
        with self.assertRaises(ValueError):
            check_pair(self.a, smoke, self.controls, self.treatments)

    def test_budget_modality_states_reward_target_rejected(self):
        for key, value in [('steps', 200704), ('observation_mode', 'proprio8'),
                           ('eval_state_ids', list(range(40, 50))), ('target_kl', .03),
                           ('reward', self.a['reward']), ('horizon', 500)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_pair(self.a, dict(self.b, **{key:value}), self.controls, self.treatments)

    def test_pose_and_inherited_sources_frozen(self):
        for key,value in [('world_offset_m',[0.,0.,.015]),('reach_scale_m',.05),
                          ('component_weights',dict(reach=.5,grasp=.1,clearance=.1,place=.3))]:
            candidate=copy.deepcopy(self.b)
            candidate['grasp_pose'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_pair(self.a,candidate,self.controls,self.treatments)
        for key in ('base_reward_source_sha256','parent_experiment_source_sha256'):
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_pair(self.a,dict(self.b,**{key:'changed'}),self.controls,self.treatments)

    def test_actual_parameters_and_states_must_match(self):
        self.treatments[701]['ppo']['learning_rate'] = .003
        with self.assertRaises(ValueError):
            check_pair(self.a, self.b, self.controls, self.treatments)
        self.treatments = copy.deepcopy(self.controls)
        self.treatments[701]['final'].pop(39)
        with self.assertRaises(ValueError):
            check_pair(self.a, self.b, self.controls, self.treatments)
        self.treatments = copy.deepcopy(self.controls)
        self.treatments.pop(703)
        with self.assertRaises(ValueError):
            check_pair(self.a, self.b, self.controls, self.treatments)


if __name__ == '__main__':
    unittest.main()
