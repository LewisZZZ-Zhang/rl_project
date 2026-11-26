"""Vision-language-proprioception fusion for standard, jointly trained PPO.

Frozen SigLIP encoders live outside the policy and rollout optimizer. This module
only consumes their patch/text features and eight-dimensional robot state.
"""

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


CAMERAS = ("agentview", "wrist")
PATCHES = 196
ENCODER_WIDTH = 768
LANGUAGE_LENGTH = 21
WIDTH = 256
STATE_INDEX = 2 * PATCHES + LANGUAGE_LENGTH
SEQUENCE_LENGTH = STATE_INDEX + 1


def multimodal_observation_space():
    """Declare frozen features, explicit language validity, and robot-only state."""
    return gym.spaces.Dict({
        "agentview": gym.spaces.Box(-np.inf, np.inf, (PATCHES, ENCODER_WIDTH), np.float32),
        "wrist": gym.spaces.Box(-np.inf, np.inf, (PATCHES, ENCODER_WIDTH), np.float32),
        "language": gym.spaces.Box(-np.inf, np.inf, (LANGUAGE_LENGTH, ENCODER_WIDTH), np.float32),
        "language_mask": gym.spaces.Box(0, 1, (LANGUAGE_LENGTH,), np.float32),
        "state": gym.spaces.Box(-np.inf, np.inf, (8,), np.float32),
    })


class MultimodalFusion(BaseFeaturesExtractor):
    """Fuse [196 visual, 196 visual, 21 language, 1 state] and read state.

The vision/language prefix is bidirectional but cannot read state. State reads
every valid position. This is a block mask, not a token-by-token causal mask.
Both PPO policy and value losses backpropagate through this shared extractor.
"""

    def __init__(self, observation_space, activation_checkpointing=True):
        """Construct two four-head, pre-LN blocks with 1024-wide feedforwards."""
        expected = multimodal_observation_space()
        if set(observation_space.spaces) != set(expected.spaces) or any(
            observation_space[key].shape != expected[key].shape for key in expected.spaces
        ):
            raise ValueError("Expected two patch grids, 21 language positions/mask and state8")
        super().__init__(observation_space, WIDTH)
        self.activation_checkpointing = activation_checkpointing
        self.visual = nn.Linear(ENCODER_WIDTH, WIDTH)
        self.language = nn.Linear(ENCODER_WIDTH, WIDTH)
        self.state = nn.Sequential(nn.Linear(8, 128), nn.GELU(), nn.Linear(128, WIDTH))
        self.position = nn.Parameter(torch.randn(1, PATCHES, WIDTH) * 0.02)
        self.camera = nn.Parameter(torch.randn(2, 1, WIDTH) * 0.02)
        self.modality = nn.Parameter(torch.randn(3, 1, WIDTH) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                WIDTH, 4, dim_feedforward=1024, dropout=0.0, activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(2)
        ])
        self.final_norm = nn.LayerNorm(WIDTH)
        mask = torch.zeros(SEQUENCE_LENGTH, SEQUENCE_LENGTH, dtype=torch.bool)
        mask[:STATE_INDEX, STATE_INDEX] = True
        self.register_buffer("attention_mask", mask, persistent=False)

    def forward(self, observations):
        """Mask padded language keys and return the final state's 256 features."""
        validity = observations["language_mask"]
        if not torch.all((validity == 0) | (validity == 1)):
            raise ValueError("language_mask must contain explicit binary validity")
        valid = validity.bool()
        if not torch.all(valid[:, 0]) or torch.any(valid[:, 1:] & ~valid[:, :-1]):
            raise ValueError("Language must contain at least EOS and use right padding")
        views = [
            self.visual(observations[key].float()) + self.position + self.camera[i] + self.modality[0]
            for i, key in enumerate(CAMERAS)
        ]
        # SigLIP already encodes language order. No additional language positions.
        language = observations["language"].float().masked_fill(~valid.unsqueeze(-1), 0)
        language = self.language(language) + self.modality[1]
        state = self.state(observations["state"].float()).unsqueeze(1) + self.modality[2]
        tokens = torch.cat([*views, language, state], dim=1)
        padding = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        padding[:, 2 * PATCHES:STATE_INDEX] = ~valid
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(
                    block, tokens, self.attention_mask, padding, use_reentrant=False,
                )
            else:
                tokens = block(tokens, src_mask=self.attention_mask, src_key_padding_mask=padding)
        return self.final_norm(tokens[:, STATE_INDEX])


def policy_kwargs():
    """Use ordinary SB3 heads and joint gradients; no detached-value policy."""
    return {
        "features_extractor_class": MultimodalFusion,
        "share_features_extractor": True,
        "net_arch": {"pi": [256, 256], "vf": [256, 256]},
        "activation_fn": nn.Tanh,
        "normalize_images": False,
    }


def parameter_counts(policy):
    """Count shared tensors once and break down all trainable policy parameters."""
    fusion = policy.features_extractor
    counts = {
        "visual_projection": sum(p.numel() for p in fusion.visual.parameters()),
        "language_projection": sum(p.numel() for p in fusion.language.parameters()),
        "state_projection": sum(p.numel() for p in fusion.state.parameters()),
        "embeddings": sum(p.numel() for p in (fusion.position, fusion.camera, fusion.modality)),
        "transformer": sum(p.numel() for p in fusion.blocks.parameters()),
        "final_norm": sum(p.numel() for p in fusion.final_norm.parameters()),
        "actor": sum(p.numel() for p in policy.mlp_extractor.policy_net.parameters())
        + sum(p.numel() for p in policy.action_net.parameters()) + policy.log_std.numel(),
        "critic": sum(p.numel() for p in policy.mlp_extractor.value_net.parameters())
        + sum(p.numel() for p in policy.value_net.parameters()),
    }
    total = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    if sum(counts.values()) != total:
        raise ValueError("Unexpected frozen, duplicated, or uncounted policy parameters")
    return {"modules": counts, "trainable": total, "trainable_M": total / 1e6}


class ArchitectureSpaceEnv(gym.Env):
    """Provide PPO construction spaces, explicitly disallowing experiment rollout."""

    def __init__(self):
        """Expose state8 and seven bounded end-effector/gripper action dimensions."""
        self.observation_space = multimodal_observation_space()
        self.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)

    def reset(self, *, seed=None, options=None):
        """Prevent treating an architecture check as a LIBERO experiment."""
        raise RuntimeError("Space-only architecture fixture: connect a real LIBERO env before training")

    def step(self, action):
        """Reject attempts to collect synthetic transitions as experiment data."""
        raise RuntimeError("Space-only architecture fixture has no transitions or rewards")
