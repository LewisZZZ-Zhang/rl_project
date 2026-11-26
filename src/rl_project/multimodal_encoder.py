"""One frozen SigLIP preprocessing path for training, rollout and evaluation."""

from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnvWrapper

from rl_project.multimodal_policy import (
    CAMERAS, ENCODER_WIDTH, LANGUAGE_LENGTH, PATCHES, multimodal_observation_space,
)


SIGLIP_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"


def check_loading(info, prefix):
    """Reject missing or randomly initialized target-branch pretrained weights."""
    if (
        info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]
        or any(key.startswith(prefix + ".") for key in info["unexpected_keys"])
    ):
        raise ValueError(f"Incomplete pretrained {prefix} loading: {info}")


class FrozenMultimodalEncoder:
    """Encode native224 RGB and full instruction tokens, outside the PPO optimizer.

Input images are RGB uint8 NCHW, already oriented consistently by the environment.
State must already use the chosen robot-state normalization. This encoder neither
normalizes state nor computes rewards. Only frozen text features are cached.
"""

    def __init__(self, model_directory, tokenizer_directory, device="cpu", precision="float32"):
        """Load both pinned pretrained towers, retaining original text padding64."""
        from transformers import SiglipImageProcessor, SiglipTextModel, SiglipTokenizer, SiglipVisionModel

        if precision not in ("float32", "bfloat16"):
            raise ValueError("Specify float32 or bfloat16 explicitly")
        self.model_directory = Path(model_directory)
        self.tokenizer_directory = Path(tokenizer_directory)
        self.device = torch.device(device)
        self.dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[precision]
        self.processor = SiglipImageProcessor.from_pretrained(model_directory, local_files_only=True)
        self.tokenizer = SiglipTokenizer.from_pretrained(tokenizer_directory, local_files_only=True)
        self.vision, vision_info = SiglipVisionModel.from_pretrained(
            model_directory, local_files_only=True, attn_implementation="sdpa", output_loading_info=True,
        )
        self.text, text_info = SiglipTextModel.from_pretrained(
            model_directory, local_files_only=True, attn_implementation="sdpa", output_loading_info=True,
        )
        check_loading(vision_info, "vision_model")
        check_loading(text_info, "text_model")
        if (
            self.vision.config.hidden_size != ENCODER_WIDTH
            or self.vision.config.image_size != 224 or self.vision.config.patch_size != 16
            or self.text.config.hidden_size != ENCODER_WIDTH
            or self.text.config.max_position_embeddings != 64
        ):
            raise ValueError("Expected SigLIP base patch16-224 with 64-position text tower")
        for model in (self.vision, self.text):
            model.requires_grad_(False).eval().to(device=self.device, dtype=self.dtype)
        self._text_cache = {}

    def assert_frozen(self):
        """Fail if either pretrained tower has entered training or gained gradients."""
        for model in (self.vision, self.text):
            if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
                raise RuntimeError("SigLIP must remain frozen and outside policy optimization")

    def encode_images(self, frames):
        """Encode fixed eight-image batches identically for rollout and evaluation."""
        frames = np.asarray(frames)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (3, 224, 224):
            raise ValueError("Expected native224 RGB uint8 NCHW images; no implicit upsampling")
        self.assert_frozen()
        result = []
        for first in range(0, len(frames), 8):
            chunk = frames[first:first + 8]
            padding = np.zeros((8 - len(chunk), 3, 224, 224), dtype=np.uint8)
            images = np.concatenate([chunk, padding]).transpose(0, 2, 3, 1)
            pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
            with torch.inference_mode():
                tokens = self.vision(pixel_values=pixels.to(self.device, dtype=self.dtype)).last_hidden_state
                if tokens.shape != (8, PATCHES, ENCODER_WIDTH):
                    raise ValueError("Unexpected visual patch dimensions")
                result.append(tokens[:len(chunk)].float().cpu().numpy().copy())
        return np.concatenate(result) if result else np.empty((0, PATCHES, ENCODER_WIDTH), np.float32)

    def encode_instruction(self, instruction):
        """Keep content plus EOS, reject overflow, then right-pad features to 21."""
        self.assert_frozen()
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Use a nonempty official task instruction")
        if instruction not in self._text_cache:
            ids = self.tokenizer(instruction, add_special_tokens=True, padding=False, truncation=False)["input_ids"]
            if not 1 <= len(ids) <= LANGUAGE_LENGTH:
                raise ValueError(f"Instruction has {len(ids)} tokens; capacity is {LANGUAGE_LENGTH}; refusing truncation")
            if ids[-1] != self.tokenizer.eos_token_id:
                raise ValueError("Expected EOS in the valid instruction prefix")
            encoded = self.tokenizer(
                instruction, add_special_tokens=True, padding="max_length", max_length=64,
                truncation=False, return_tensors="pt",
            )
            if encoded["input_ids"].shape != (1, 64) or encoded["input_ids"][0, :len(ids)].tolist() != ids:
                raise ValueError("Text encoder preprocessing changed instruction tokens")
            # Match pretrained SigLIP's padded64 encoding. The separate fusion
            # mask uses the original length, because PAD and EOS share ID 1.
            with torch.inference_mode():
                features = self.text(input_ids=encoded["input_ids"].to(self.device)).last_hidden_state
                valid = features[0, :len(ids)].float().cpu().numpy()
            language = np.zeros((LANGUAGE_LENGTH, ENCODER_WIDTH), np.float32)
            language[:len(ids)] = valid
            mask = np.zeros(LANGUAGE_LENGTH, np.float32)
            mask[:len(ids)] = 1
            self._text_cache[instruction] = (language, mask)
        language, mask = self._text_cache[instruction]
        return language.copy(), mask.copy()

    def encode_observations(self, observations, instructions):
        """Map one raw batch to policy features, using the same path in every phase."""
        if set(observations) != {"state", *CAMERAS}:
            raise ValueError("Only native cameras and robot state8 are accepted")
        state = np.asarray(observations["state"], dtype=np.float32)
        if state.ndim != 2 or state.shape[1] != 8 or len(instructions) != len(state):
            raise ValueError("Expected one instruction per eight-dimensional robot state")
        if not len(state):
            raise ValueError("An observation batch cannot be empty")
        frames = np.stack([observations[key] for key in CAMERAS], axis=1)
        if frames.shape != (len(state), 2, 3, 224, 224):
            raise ValueError("Expected exactly two native224 images per observation")
        tokens = self.encode_images(frames.reshape(-1, 3, 224, 224)).reshape(len(state), 2, PATCHES, ENCODER_WIDTH)
        language, masks = zip(*(self.encode_instruction(text) for text in instructions))
        encoded = dict(state=state.copy(), agentview=tokens[:, 0], wrist=tokens[:, 1],
                       language=np.stack(language), language_mask=np.stack(masks))
        if not all(np.isfinite(value).all() for value in encoded.values()):
            raise ValueError("Nonfinite observation features")
        return encoded


class MultimodalVecObservations(VecEnvWrapper):
    """Encode fixed-task-per-environment batches and terminal bootstrap frames.

The environment must supply native rewards and success termination. This wrapper
passes rewards/dones through unchanged. Dynamic task switching needs a separate
instruction provider; a static instruction per environment is explicit here.
"""

    def __init__(self, venv, encoder, instructions):
        """Bind one official instruction to each vector-environment slot."""
        if len(instructions) != venv.num_envs or not all(isinstance(x, str) and x.strip() for x in instructions):
            raise ValueError("One nonempty fixed task instruction is required per environment")
        self.encoder = encoder
        self.instructions = tuple(instructions)
        super().__init__(venv, observation_space=multimodal_observation_space())

    def reset(self):
        """Apply the shared image/text encoding path to reset observations."""
        return self.encoder.encode_observations(self.venv.reset(), self.instructions)

    def step_wait(self):
        """Preserve native transitions and encode terminal observations consistently."""
        observations, rewards, dones, infos = self.venv.step_wait()
        encoded = self.encoder.encode_observations(observations, self.instructions)
        terminals = [i for i, info in enumerate(infos) if "terminal_observation" in info]
        if terminals:
            raw = {key: np.stack([infos[i]["terminal_observation"][key] for i in terminals])
                   for key in observations}
            terminal_features = self.encoder.encode_observations(raw, [self.instructions[i] for i in terminals])
            for row, index in enumerate(terminals):
                infos[index]["terminal_observation"] = {key: value[row] for key, value in terminal_features.items()}
        return encoded, rewards, dones, infos
