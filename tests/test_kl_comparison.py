"""Prevent final comparisons from silently accepting altered budgets or inputs."""
import copy
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_kl_experiment import check_pair
from optimizer_logs import read_updates


class KLComparisonTest(unittest.TestCase):
    def setUp(self):
        self.control_cfg = dict(engineering_smoke=False, steps=1003520, observation_mode='proprio8_rgb')
        self.treatment_cfg = dict(self.control_cfg, experiment='drawer_visual_shaped_target_kl_v1', target_kl=.02)
        self.control = {601: dict(ppo=dict(seed=601, learning_rate=.0003), final={30: 0, 31: 0})}
        self.treatment = copy.deepcopy(self.control)
        self.treatment[601]['ppo']['target_kl'] = .02

    def test_single_change_accepted(self):
        check_pair(self.control_cfg, self.treatment_cfg, self.control, self.treatment)

    def test_bowl_task_must_use_its_own_experiment_label(self):
        control = dict(self.control_cfg, task='place_bowl')
        treatment = dict(self.treatment_cfg, task='place_bowl', experiment='bowl_visual_shaped_target_kl_v1')
        check_pair(control, treatment, self.control, self.treatment)
        with self.assertRaises(ValueError):
            check_pair(control, dict(treatment, experiment='drawer_visual_shaped_target_kl_v1'), self.control, self.treatment)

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


class OptimizerLogTest(unittest.TestCase):
    def trace(self, counters, times):
        return [dict(zip(('train/n_updates', 'time/total_timesteps', 'train/approx_kl',
                         'train/clip_fraction', 'train/std'), (counter, step, .02, .1, .8)))
                for counter, step in zip(counters, times)]

    def load(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'progress.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return read_updates(path, 3072)

    def test_variable_epochs_retain_and_align_final_dump(self):
        result = self.load(self.trace([4, 6, 11], [2048, 3072, '']))
        self.assertEqual([r['optimizer_environment_steps'] for r in result], [1024, 2048, 3072])

    def test_missing_final_dump_rejected(self):
        with self.assertRaisesRegex(ValueError, 'including final dump'):
            self.load(self.trace([4, 6], [2048, 3072]))

    def test_duplicate_or_misaligned_dump_rejected(self):
        for counters, times in [([4, 4, 10], [2048, 3072, '']), ([4, 6, 11], [1024, 3072, ''])]:
            with self.assertRaises(ValueError):
                self.load(self.trace(counters, times))
