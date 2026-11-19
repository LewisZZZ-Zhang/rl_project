"""Guard the paired controls against unnoticed multi-parameter changes."""
import copy
import unittest
from rl_project.kl_train import matched_parameters


class KLProtocolTest(unittest.TestCase):
    def setUp(self):
        self.manifests = [dict(seed=s, ppo=dict(seed=s, learning_rate=0.0003,
                            n_epochs=10, policy_kwargs={'net_arch': [64, 64]})) for s in (601, 602, 603)]

    def test_only_target_changes_and_control_is_not_mutated(self):
        original = copy.deepcopy(self.manifests)
        result = matched_parameters(self.manifests)
        self.assertEqual(result.pop('target_kl'), 0.02)
        expected = dict(original[0]['ppo'])
        expected.pop('seed')
        self.assertEqual(result, expected)
        self.assertEqual(self.manifests, original)

    def test_mixed_control_hyperparameters_rejected(self):
        self.manifests[1]['ppo']['learning_rate'] = 0.003
        with self.assertRaisesRegex(ValueError, 'parameters differ'):
            matched_parameters(self.manifests)

    def test_seed_mismatch_rejected(self):
        self.manifests[0]['ppo']['seed'] = 603
        with self.assertRaisesRegex(ValueError, 'seed mismatch'):
            matched_parameters(self.manifests)

    def test_existing_target_and_missing_controls_rejected(self):
        self.manifests[0]['ppo']['target_kl'] = 0.01
        with self.assertRaisesRegex(ValueError, 'already uses'):
            matched_parameters(self.manifests)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            matched_parameters([])
