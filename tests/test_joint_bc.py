"""Check joint BC's equal-task exposure and normalization, independent of images."""

import unittest
import numpy as np
from rl_project.joint_bc import balanced_demo_order, balanced_state_moments


class JointBCTests(unittest.TestCase):
    """Prevent long demonstrations from silently dominating the shared normalizer."""

    def test_all_training_frames_and_no_validation_ids(self):
        """Oversampling covers every train frame and never adds held-out IDs."""
        train=np.array([0,1,2]);order=balanced_demo_order(train,8,np.random.default_rng(11))
        self.assertEqual(len(order),8);self.assertEqual(set(order),set(train))
        self.assertEqual(set(order[:3]),set(train))

    def test_equal_task_not_equal_frame_weight(self):
        """Unequal dataset lengths still produce the intended mixture moments."""
        tasks=[np.zeros((2,8)),np.full((20,8),2),np.full((200,8),4),np.full((2000,8),6)]
        mean,var=balanced_state_moments(tasks)
        np.testing.assert_array_equal(mean,np.full(8,3.))
        np.testing.assert_array_equal(var,np.full(8,5.))


if __name__=='__main__':unittest.main()
