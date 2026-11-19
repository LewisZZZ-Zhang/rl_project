"""Prevent final comparisons from silently accepting altered budgets or inputs."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_kl_experiment import check_pair


class KLComparisonTest(unittest.TestCase):
    def setUp(self):
        self.control_cfg = dict(engineering_smoke=False, steps=1003520, observation_mode='proprio8_rgb')
        self.treatment_cfg = dict(self.control_cfg, experiment='drawer_visual_shaped_target_kl_v1', target_kl=.02)
        self.control = {601: dict(ppo=dict(seed=601, learning_rate=.0003), final={30: 0, 31: 0})}
        self.treatment = copy.deepcopy(self.control)
        self.treatment[601]['ppo']['target_kl'] = .02

    def test_single_change_accepted(self):
        check_pair(self.control_cfg, self.treatment_cfg, self.control, self.treatment)

    def test_budget_or_modality_change_rejected(self):
        for key, value in [('steps', 2048), ('observation_mode', 'proprio8'), ('engineering_smoke', True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_pair(self.control_cfg, dict(self.treatment_cfg, **{key: value}), self.control, self.treatment)

    def test_second_algorithm_change_rejected(self):
        self.treatment[601]['ppo']['learning_rate'] = .003
        with self.assertRaises(ValueError):
            check_pair(self.control_cfg, self.treatment_cfg, self.control, self.treatment)

    def test_unpaired_state_rejected(self):
        self.treatment[601]['final'] = {30: 0, 32: 0}
        with self.assertRaises(ValueError):
            check_pair(self.control_cfg, self.treatment_cfg, self.control, self.treatment)
