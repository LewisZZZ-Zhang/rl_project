"""Verify reward accounting and the trainable paths that define this experiment."""
import unittest
import numpy as np
import gymnasium as gym
import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from ppo_report.env import progress, image_input, axis_angle
from ppo_report.vision import policy_kwargs


class CoreTests(unittest.TestCase):
    """Check invariants whose failure would invalidate reward/model comparisons."""
    def test_reward_accounting(self):
        """Forward, backward and stationary moves telescope for both task directions."""
        for start,goal in [(-.15,0.),(0.,-.14)]:
            q=[start,start+.5*(goal-start),start+.2*(goal-start),start+.2*(goal-start),goal]
            p=[progress(x,start,goal) for x in q]
            r=np.diff(p)-.001
            self.assertGreater(r[0],0);self.assertLess(r[1],0);self.assertAlmostEqual(r[2],-.001)
            self.assertAlmostEqual(sum(r),1.-.004)
            self.assertEqual(progress(goal+(goal-start),start,goal),1.)
            self.assertEqual(progress(start-(goal-start),start,goal),0.)

    def test_inputs(self):
        """The image path rotates both axes and returns fixed CHW uint8 pixels."""
        x=np.zeros((256,256,3),np.uint8);x[:128,:128]=255
        y=image_input(x)
        self.assertEqual(y.shape,(3,224,224));self.assertEqual(y.dtype,np.uint8)
        self.assertEqual(int(y[:,180,180].min()),255);self.assertEqual(int(y[:,20,20].max()),0)
        np.testing.assert_array_equal(axis_angle([0,0,0,1]),np.zeros(3))

    def test_actor_critic_gradients(self):
        """Both heads train the projection, while their private MLPs remain separate."""
        torch.set_num_threads(1)
        spaces=gym.spaces.Dict({k:gym.spaces.Box(-np.inf,np.inf,(n,),np.float32)
                              for k,n in [('state',8),('agent_features',2048),('wrist_features',2048)]})
        policy=MultiInputActorCriticPolicy(spaces,gym.spaces.Box(-1.,1.,(7,),np.float32),lambda _:3e-4,**policy_kwargs())
        self.assertEqual(sum(p.numel() for p in policy.parameters()),793871)
        obs={k:torch.randn(4,*v.shape) for k,v in spaces.spaces.items()}
        for head in ['actor','critic']:
            policy.zero_grad(set_to_none=True)
            loss=policy.get_distribution(obs).distribution.mean.square().mean() if head=='actor' else policy.predict_values(obs).square().mean()
            loss.backward()
            self.assertGreater(float(policy.features_extractor.agent[0].weight.grad.abs().sum()),0)
            self.assertGreater(float(policy.features_extractor.wrist[0].weight.grad.abs().sum()),0)
            untouched=policy.mlp_extractor.value_net if head=='actor' else policy.mlp_extractor.policy_net
            self.assertTrue(all(p.grad is None for p in untouched.parameters()))


if __name__=='__main__':
    unittest.main()
