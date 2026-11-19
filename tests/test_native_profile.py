"""Ensure migration profiles preserve source and simulator compatibility checks."""
import copy
import unittest
from rl_project.native_train import check_runtime_change


class NativeProfileTest(unittest.TestCase):
    def setUp(self):
        self.reference = dict(implementation_sha256="source", extension_sha256={"env": "environment"},
                              libero_commit="revision",
                              runtime_versions={"torch": "2.5.1+cu124", "mujoco": "2.3.7", "numpy": "1.23.5"})

    def test_torch_change_allowed(self):
        actual = copy.deepcopy(self.reference)
        actual["runtime_versions"]["torch"] = "2.7.1+cu128"
        check_runtime_change(self.reference, actual)
        self.assertEqual(self.reference["runtime_versions"]["torch"], "2.5.1+cu124")

    def test_other_changes_rejected(self):
        for field, value in (("implementation_sha256", "changed"),
                             ("extension_sha256", {"env": "changed"}),
                             ("libero_commit", "changed")):
            actual = copy.deepcopy(self.reference)
            actual[field] = value
            with self.assertRaises(ValueError):
                check_runtime_change(self.reference, actual)
        actual = copy.deepcopy(self.reference)
        actual["runtime_versions"]["numpy"] = "2.0"
        with self.assertRaises(ValueError):
            check_runtime_change(self.reference, actual)
