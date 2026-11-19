"""Reject camera comparisons that also change representation, PPO or task scope."""
import copy
import json
import sys
import unittest

from rl_project.paths import ROOT
from rl_project.siglip_resolution_train import check_protocol, EXPERIMENT, KIND
sys.path.insert(0,str(ROOT/'scripts'))
from compare_kl_experiment import check_pair


class ResolutionProtocolTest(unittest.TestCase):
    def setUp(self):
        self.a=json.loads((ROOT/'configs/native-5090/siglip/formal.json').read_text())
        self.b=copy.deepcopy(self.a)
        self.b.update(experiment=EXPERIMENT)
        self.b['visual_representation'].update(kind=KIND,camera_render_shape=[3,224,224],
            parent_source_sha256=self.a['visual_representation']['source_sha256'])
        self.controls={s:dict(ppo=dict(self.a['ppo_parameters'],seed=s),final={i:0 for i in range(30,40)}) for s in self.a['seeds']}
        self.treatments=copy.deepcopy(self.controls)

    def test_resolution_only_and_explicit_smoke(self):
        check_pair(self.a,self.b,self.controls,self.treatments)
        smoke=dict(self.b,phase='engineering',seeds=[997,998,999],steps=2048,horizon=8,
                   eval_every=1024,retained_steps=[1024],engineering_smoke=True)
        check_protocol(self.a,smoke,True)
        with self.assertRaises(ValueError):check_pair(self.a,smoke,self.controls,self.treatments)

    def test_representation_changes_rejected(self):
        for key,value in [('camera_render_shape',[3,128,128]),('spatial_pool',[4,4]),
                          ('precision','float32'),('model_input_shape',[3,384,384]),('fixed_image_batch',16),
                          ('expected_encoder_weight_sha256','changed'),('projection_per_camera',256)]:
            wrong=copy.deepcopy(self.b);wrong['visual_representation'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):check_protocol(self.a,wrong)

    def test_task_and_ppo_changes_rejected(self):
        for key,value in [('reward','original_sparse'),('steps',200704),('eval_state_ids',list(range(40,50))),('horizon',500)]:
            wrong=dict(self.b,**{key:value})
            with self.subTest(key=key),self.assertRaises(ValueError):check_protocol(self.a,wrong)
        wrong=copy.deepcopy(self.b);wrong['ppo_parameters']['target_kl']=None
        with self.assertRaises(ValueError):check_protocol(self.a,wrong)

    def test_saved_parameters_and_coverage_rejected(self):
        wrong=copy.deepcopy(self.treatments);wrong[701]['ppo']['learning_rate']=.003
        with self.assertRaises(ValueError):check_pair(self.a,self.b,self.controls,wrong)
        wrong=copy.deepcopy(self.treatments);wrong[702]['final'].pop(39)
        with self.assertRaises(ValueError):check_pair(self.a,self.b,self.controls,wrong)
        wrong=copy.deepcopy(self.treatments);wrong.pop(703)
        with self.assertRaises(ValueError):check_pair(self.a,self.b,self.controls,wrong)


if __name__=='__main__':unittest.main()
