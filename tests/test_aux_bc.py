"""Actual-initializer auxiliary BC gates; no simulator or new research run."""
import copy
import hashlib
import inspect
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
from rl_project.bc_initialize import load_data, tensor_hash, value_head_hash
from rl_project.paths import ROOT
from rl_project.ppo_aux_bc import AuxiliaryBCPPO, DemonstrationStream, UPSTREAM_TRAIN_SHA256


class AuxiliaryGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source=ROOT/'outputs/bc_learning_rate/libero_preflight/runs/seed997'
        cls.cfg=json.loads((cls.source/'manifest.json').read_text())['config']
        spec=cls.cfg['bc_initialization']
        cls.data=load_data(ROOT/spec['dataset_root'],spec['selected_state_ids'])

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime')
        self.folder=Path(self.tmp.name)
        self.model=AuxiliaryBCPPO.load(self.source/'bc_model.zip',device='cuda',learning_rate=3e-5)
        for group in self.model.policy.optimizer.param_groups:group['lr']=3e-5
        with (self.source/'bc_vecnormalize.pkl').open('rb') as f:self.norm=pickle.load(f)
        self.norm.training=False

    def tearDown(self):
        if hasattr(self.model,'_bc_stream'):self.model._bc_stream.close()
        self.tmp.cleanup()

    def test_zero_has_no_data_or_rng(self):
        numpy_state=copy.deepcopy(np.random.get_state());torch_state=torch.get_rng_state().clone()
        self.model.configure_auxiliary(0.)
        self.assertFalse(hasattr(self.model,'_bc_stream'))
        self.assertTrue(np.array_equal(numpy_state[1],np.random.get_state()[1]))
        self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
        with self.assertRaises(ValueError):self.model.configure_auxiliary(0.,data=self.data)

    def test_source_preserves_upstream_and_post_kl_order(self):
        original=inspect.getsource(PPO.train)
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),UPSTREAM_TRAIN_SHA256)
        actual=inspect.getsource(AuxiliaryBCPPO.train)
        first=actual.index('                # The auxiliary batch')
        last=actual.index('                # Optimization step',first)
        actual=actual[:first]+actual[last:]
        start=actual.index('                if self.bc_coefficient > 0:')
        end=actual.index('\n            self._n_updates',start)
        actual=actual[:start]+actual[end:]
        self.assertEqual(actual,original)
        actual=inspect.getsource(AuxiliaryBCPPO.train)
        self.assertLess(actual.index('if self.target_kl is not None'),actual.index('self._bc_stream.loss'))
        self.assertLess(actual.index('self.policy.optimizer.step()'),actual.index('self._bc_stream.record_step'))

    def test_positive_gradient_scope_normalization_sampling_reload(self):
        before=copy.deepcopy(vars(self.norm.obs_rms['state']))
        numpy_state=copy.deepcopy(np.random.get_state());torch_state=torch.get_rng_state().clone()
        old=tensor_hash(self.model.policy.state_dict());critic=value_head_hash(self.model.policy)
        self.model.configure_auxiliary(.1,self.data,self.norm,self.folder/'losses.jsonl')
        stream=self.model._bc_stream
        loss=stream.loss(self.model.policy)
        self.model.policy.optimizer.zero_grad();(.1*loss).backward()
        self.assertTrue(all(p.grad is None for n,p in self.model.policy.named_parameters()
            if n.startswith(('value_net.','mlp_extractor.value_net.'))))
        self.assertIsNotNone(self.model.policy.log_std.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.policy.features_extractor.parameters()))
        torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(),.5)
        self.model.policy.optimizer.step();stream.record_step(loss,.1,0)
        self.model.bc_accounting=stream.accounting()
        self.assertNotEqual(old,tensor_hash(self.model.policy.state_dict()))
        self.assertEqual(critic,value_head_hash(self.model.policy))
        self.assertTrue(np.array_equal(numpy_state[1],np.random.get_state()[1]))
        self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
        for key in before:self.assertTrue(np.array_equal(before[key],getattr(self.norm.obs_rms['state'],key)))
        expected=np.random.default_rng(200997).integers(6369,size=256).astype('<i4').tobytes()
        self.assertEqual(stream.accounting()['indices_sha256'],hashlib.sha256(expected).hexdigest())
        self.assertEqual(stream.accounting()['sample_exposures'],256)
        self.model.save(self.folder/'model')
        saved,_,_=load_from_zip_file(self.folder/'model.zip',device='cpu')
        self.assertNotIn('_bc_stream',saved)
        restored=AuxiliaryBCPPO.load(self.folder/'model.zip',device='cpu')
        generic=PPO.load(self.folder/'model.zip',device='cpu')
        self.assertEqual(tensor_hash(restored.policy.state_dict()),tensor_hash(generic.policy.state_dict()))
        self.assertEqual(tensor_hash(restored.policy.state_dict()),tensor_hash(self.model.policy.state_dict()))
        self.assertEqual(restored.bc_coefficient,.1)
        self.assertEqual(restored.bc_accounting,self.model.bc_accounting)
        self.assertFalse(hasattr(restored,'_bc_stream'))

    def test_reject_unplanned_coefficient(self):
        for coefficient in (-.1,.2,float('nan')):
            with self.assertRaises(ValueError):self.model.configure_auxiliary(coefficient)


if __name__=='__main__':unittest.main()
