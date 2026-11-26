"""Guard multimodal masking, PPO gradient paths and terminal preprocessing."""

from pathlib import Path
import sys
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_multimodal_architecture import check_policy, sample_features
from rl_project.multimodal_policy import MultimodalFusion, multimodal_observation_space
from rl_project.multimodal_encoder import MultimodalVecObservations


class TerminalFixture(gym.Env):
    """Small test environment whose success and timeout terminal frames differ."""

    def __init__(self, timeout=False):
        """Expose distinguishable reset and terminal native224 observations."""
        self.timeout = timeout
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
            "agentview": gym.spaces.Box(0, 255, (3, 224, 224), np.uint8),
            "wrist": gym.spaces.Box(0, 255, (3, 224, 224), np.uint8),
        })

    def observation(self, marker):
        """Use a scalar marker in every raw feature to reveal autoreset mix-ups."""
        return {key: np.full(space.shape, marker, space.dtype) for key, space in self.observation_space.spaces.items()}

    def reset(self, *, seed=None, options=None):
        """Return marker zero when DummyVecEnv automatically resets."""
        super().reset(seed=seed)
        return self.observation(0), {}

    def step(self, action):
        """Emit native success reward or a timeout with a distinct final frame."""
        return self.observation(7), float(not self.timeout), not self.timeout, self.timeout, {"is_success": not self.timeout}


class RecordingEncoder:
    """Record terminal instruction routing without needing pretrained assets."""

    def __init__(self):
        """Create a call log inspected by the wrapper integration check."""
        self.calls = []

    def encode_observations(self, observations, instructions):
        """Copy state markers and record the instruction associated with each slot."""
        self.calls.append((observations["state"].copy(), tuple(instructions)))
        values = sample_features(len(instructions))
        values["state"] = observations["state"].copy()
        return values


class MultimodalArchitectureTest(unittest.TestCase):
    """Check behavior beyond a forward-pass or parameter-count assertion."""

    @classmethod
    def setUpClass(cls):
        """Keep tiny CPU engineering probes from oversubscribing the machine."""
        torch.set_num_threads(2)

    def test_policy_gradients_padding_modalities_and_serialization(self):
        """Both heads must train fusion; padding must not affect actions/features."""
        with tempfile.TemporaryDirectory() as directory:
            report = check_policy(directory)
        self.assertTrue(report["passed"])
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(report["parameters"]["trainable"], 2324623)

    def test_reject_privileged_state_and_bad_language_masks(self):
        """Do not accept state87, missing EOS masks, holes or fractional validity."""
        invalid = multimodal_observation_space()
        invalid.spaces["state"] = gym.spaces.Box(-np.inf, np.inf, (87,), np.float32)
        with self.assertRaises(ValueError):
            MultimodalFusion(invalid)
        extractor = MultimodalFusion(multimodal_observation_space())
        for bad in (np.zeros(21), np.full(21, 0.5), np.array([1, 0, 1] + [0] * 18)):
            observations = {key: torch.from_numpy(value) for key, value in sample_features().items()}
            observations["language_mask"][0] = torch.as_tensor(bad)
            with self.assertRaises(ValueError):
                extractor(observations)

    def test_joint_state_and_language_attention_without_padding_leak(self):
        """Valid EOS features receive gradients while padded language cannot leak."""
        extractor = MultimodalFusion(multimodal_observation_space(), activation_checkpointing=False)
        observations = {key: torch.from_numpy(value) for key, value in sample_features().items()}
        observations["language"].requires_grad_(True)
        extractor(observations)[:, 0].sum().backward()
        gradient = observations["language"].grad
        self.assertGreater(float(gradient[0, 4].abs().sum()), 0)  # EOS is valid.
        self.assertEqual(float(gradient[0, 5:].abs().sum()), 0)

    def test_checkpointed_and_direct_attention_agree(self):
        """Memory-saving checkpointing must preserve output and parameter gradients."""
        extractor = MultimodalFusion(multimodal_observation_space())
        observations = {key: torch.from_numpy(value) for key, value in sample_features().items()}
        first = extractor(observations)
        first[:, 0].sum().backward()
        gradient = extractor.blocks[0].self_attn.in_proj_weight.grad.clone()
        extractor.zero_grad(set_to_none=True)
        extractor.activation_checkpointing = False
        second = extractor(observations)
        second[:, 0].sum().backward()
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(gradient, extractor.blocks[0].self_attn.in_proj_weight.grad, rtol=0, atol=0)

    def test_terminal_encoding_preserves_native_rewards_and_instructions(self):
        """Preserve success/timeout semantics and encode final, not reset, frames."""
        raw = DummyVecEnv([lambda: TerminalFixture(False), lambda: TerminalFixture(True)])
        encoder = RecordingEncoder()
        env = MultimodalVecObservations(raw, encoder, ["close drawer", "open drawer"])
        try:
            env.reset()
            obs, reward, done, infos = env.step(np.zeros((2, 7), np.float32))
            np.testing.assert_array_equal(reward, [1, 0])
            self.assertTrue(done.all())
            np.testing.assert_array_equal(obs["state"], 0)
            for info in infos:
                np.testing.assert_array_equal(info["terminal_observation"]["state"], 7)
            self.assertFalse(infos[0]["TimeLimit.truncated"])
            self.assertTrue(infos[1]["TimeLimit.truncated"])
            self.assertTrue(infos[0]["is_success"])
            self.assertEqual(encoder.calls[-1][1], ("close drawer", "open drawer"))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
