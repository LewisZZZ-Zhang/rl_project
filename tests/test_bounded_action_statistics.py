import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rl_project.squashed_gsde import bounded_moments, marginal_noise_statistics


class BoundedStatisticsTests(unittest.TestCase):
    def test_moments_against_dense_normal_integral(self):
        z = np.linspace(-10,10,200001)
        density = np.exp(-z*z/2)/np.sqrt(2*np.pi)
        for mean,std in [(0.,.1),(2.,1.),(-6.,2.),(20.,1.)]:
            a = np.tanh(mean+std*z)
            expected = np.trapz(a*density,z)
            deviation = np.sqrt(np.trapz((a-expected)**2*density,z))
            actual = bounded_moments(mean,std,256)
            np.testing.assert_allclose(actual,[expected,deviation],rtol=0,atol=1e-7)

    def test_statistics_leave_rng_mode_and_latents_unchanged(self):
        mean = torch.tensor([[0.,2.,-6.,20.]])
        std = torch.tensor([[.1,1.,2.,1.]])
        distribution = SimpleNamespace(distribution=torch.distributions.Normal(mean,std))
        class Policy:
            training=True
            def set_training_mode(self,value):self.training=value
            def obs_to_tensor(self,observations):return observations,False
            def get_distribution(self,tensors):return distribution
        model = SimpleNamespace(policy=Policy())
        rng = torch.get_rng_state().clone()
        numpy_rng = np.random.get_state()
        stats = marginal_noise_statistics(model,{'state':np.zeros((1,8))})
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        after = np.random.get_state()
        self.assertEqual(numpy_rng[0],after[0])
        np.testing.assert_array_equal(numpy_rng[1],after[1])
        self.assertEqual(numpy_rng[2:],after[2:])
        self.assertTrue(model.policy.training)
        self.assertEqual(stats['expected_outside_bounds_fraction'],0)
        self.assertLess(stats['marginal_std_max'],1)
        self.assertGreater(stats['expected_saturation_fraction'],.25)
        self.assertLess(stats['quadrature_128_256_max_abs_difference'],1e-6)
        self.assertEqual(stats['latent_abs_mean_max'],20)
        torch.testing.assert_close(mean,torch.tensor([[0.,2.,-6.,20.]]))


if __name__=='__main__':
    unittest.main()
