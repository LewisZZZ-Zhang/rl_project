"""Check explicit deterministic-mode setup before CUDA context creation."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_report_ppo import configure_computation


class ComputationPolicyTests(unittest.TestCase):
    """Keep research reproducibility controls explicit and fail on late setup."""

    def setUp(self):
        self.previous = (torch.are_deterministic_algorithms_enabled(),
                         torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)

    def tearDown(self):
        torch.use_deterministic_algorithms(self.previous[0])
        torch.backends.cudnn.benchmark = self.previous[1]
        torch.backends.cudnn.deterministic = self.previous[2]

    def test_opt_in_sets_actual_runtime_flags(self):
        with patch.dict(os.environ,{},clear=False),patch('torch.cuda.is_initialized',return_value=False):
            result = configure_computation({'deterministic_computation':True})
            self.assertTrue(result['algorithms_enabled'])
            self.assertEqual(result['cublas_workspace_config'],':4096:8')
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)

    def test_late_configuration_fails(self):
        with patch('torch.cuda.is_initialized',return_value=True):
            with self.assertRaises(RuntimeError):
                configure_computation({'deterministic_computation':True})

    def test_strings_are_not_boolean_flags(self):
        with self.assertRaises(ValueError):
            configure_computation({'deterministic_computation':'false'})

    def test_legacy_default_does_not_silently_opt_in(self):
        with patch('torch.cuda.is_initialized',return_value=False):
            result = configure_computation({})
            self.assertFalse(result['requested'])
            self.assertFalse(result['algorithms_enabled'])


if __name__=='__main__':
    unittest.main()
