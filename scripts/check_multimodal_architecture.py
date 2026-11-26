"""Build and verify the proposed PPO architecture without collecting transitions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
from stable_baselines3 import PPO
import stable_baselines3

from rl_project.multimodal_policy import (
    ArchitectureSpaceEnv, LANGUAGE_LENGTH, STATE_INDEX, SEQUENCE_LENGTH,
    parameter_counts, policy_kwargs,
)


def sample_features(batch_size=2):
    """Create reproducible feature fixtures, including unequal instruction lengths."""
    rng = np.random.default_rng(901)
    values = {
        "state": rng.normal(size=(batch_size, 8)).astype(np.float32),
        "agentview": rng.normal(size=(batch_size, 196, 768)).astype(np.float32),
        "wrist": rng.normal(size=(batch_size, 196, 768)).astype(np.float32),
        "language": rng.normal(size=(batch_size, 21, 768)).astype(np.float32),
        "language_mask": np.ones((batch_size, 21), np.float32),
    }
    values["language_mask"][0, 5:] = 0
    return values


def assert_gradient(module):
    """Require finite, nonzero gradients in a specified computational branch."""
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) for g in gradients)


def check_policy(output, device="cpu"):
    """Verify joint gradients, masking, modality sensitivity and PPO save/reload."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = PPO(
        "MultiInputPolicy", ArchitectureSpaceEnv(), policy_kwargs=policy_kwargs(),
        n_steps=8, batch_size=8, seed=901, device=device,
    )
    policy = model.policy
    raw = sample_features()
    observations, _ = policy.obs_to_tensor(raw)
    counts = parameter_counts(policy)
    assert counts["trainable"] == 2_324_623
    assert policy.pi_features_extractor is policy.vf_features_extractor
    policy.set_training_mode(True)
    # These are gradient probes, not an optimizer update or experiment training.
    gradient_checks = {}
    for branch in ("actor", "critic"):
        policy.optimizer.zero_grad(set_to_none=True)
        if branch == "actor":
            distribution = policy.get_distribution(observations)
            loss = -distribution.log_prob(torch.full((2, 7), 0.25, device=model.device)).mean()
            inactive = policy.value_net
        else:
            loss = (policy.predict_values(observations) - 0.7).square().mean()
            inactive = policy.action_net
        loss.backward()
        for module in (
            policy.features_extractor.visual, policy.features_extractor.language,
            policy.features_extractor.state, *policy.features_extractor.blocks,
            *(block.self_attn for block in policy.features_extractor.blocks),
        ):
            assert_gradient(module)
        assert all(p.grad is None for p in inactive.parameters())
        gradient_checks[branch + "_reaches_fusion_attention_and_all_projections"] = True
    policy.optimizer.zero_grad(set_to_none=True)
    policy.set_training_mode(False)
    with torch.no_grad():
        fused = policy.extract_features(observations)
        values = policy.predict_values(observations)
        means = policy.get_distribution(observations).distribution.mean
        assert fused.shape == (2, 256) and values.shape == (2, 1) and means.shape == (2, 7)
        assert all(torch.isfinite(x).all() for x in (fused, values, means))
        padded = {key: value.clone() for key, value in observations.items()}
        padded["language"][0, 5:] = 1e6
        torch.testing.assert_close(policy.extract_features(padded), fused, rtol=0, atol=0)
        sensitivity = {}
        for key in ("agentview", "wrist", "language", "state"):
            changed = {name: value.clone() for name, value in observations.items()}
            changed[key].neg_()
            delta = float((policy.extract_features(changed) - fused).abs().max())
            assert delta > 1e-6, key
            sensitivity[key] = delta
        # Inference alone has no optimizer state and has collected no RL steps.
        assert model.num_timesteps == 0 and not policy.optimizer.state
        model.save(output / "architecture_untrained.zip")
        restored = PPO.load(output / "architecture_untrained.zip", device=device)
        restored.policy.set_training_mode(False)
        torch.testing.assert_close(
            restored.policy.get_distribution(observations).distribution.mean, means, rtol=0, atol=0,
        )
        torch.testing.assert_close(restored.policy.predict_values(observations), values, rtol=0, atol=0)
        actions, _ = restored.predict(raw, deterministic=True)
        assert actions.shape == (2, 7) and np.all(np.abs(actions) <= 1)
    mask = policy.features_extractor.attention_mask
    assert not mask[STATE_INDEX].any() and mask[:STATE_INDEX, STATE_INDEX].all()
    result = {
        "passed": True, "engineering_only": True, "experiment_started": False,
        "environment_steps": model.num_timesteps, "optimizer_steps": 0,
        "sequence_shape": [SEQUENCE_LENGTH, 256], "state_index": STATE_INDEX,
        "actor_mean_shape": [2, 7], "critic_shape": [2, 1],
        "parameters": counts, "gradients": gradient_checks,
        "padding_invariant": True, "modality_feature_max_deltas": sensitivity,
        "checkpoint_roundtrip_exact": True,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "stable_baselines3": stable_baselines3.__version__},
    }
    model.get_env().close()
    return result


def check_encoder(model_directory, tokenizer_directory, instruction_csv, device="cpu", precision="float32"):
    """Exercise actual pretrained weights and all 40 instructions without rollout."""
    from rl_project.multimodal_encoder import FrozenMultimodalEncoder
    from rl_project.multimodal_policy import MultimodalFusion, multimodal_observation_space

    encoder = FrozenMultimodalEncoder(model_directory, tokenizer_directory, device=device, precision=precision)
    with Path(instruction_csv).open() as stream:
        rows = list(csv.DictReader(stream))
    instructions = [row["instruction"] for row in rows]
    assert len(instructions) == 40
    lengths = [int(encoder.encode_instruction(text)[1].sum()) for text in instructions]
    assert max(lengths) == LANGUAGE_LENGTH and min(lengths) == 5
    rng = np.random.default_rng(42)
    raw = dict(state=np.zeros((1, 8), np.float32),
               agentview=rng.integers(0, 256, (1, 3, 224, 224), dtype=np.uint8),
               wrist=rng.integers(0, 256, (1, 3, 224, 224), dtype=np.uint8))
    longest = instructions[lengths.index(max(lengths))]
    first = encoder.encode_observations(raw, [longest])
    second = encoder.encode_observations(raw, [longest])
    assert all(np.array_equal(first[key], second[key]) for key in first)
    extractor = MultimodalFusion(multimodal_observation_space()).to(device)
    fused = extractor({key: torch.from_numpy(value).to(device) for key, value in first.items()})
    fused.square().mean().backward()
    assert_gradient(extractor.language)
    encoder.assert_frozen()
    frozen = sum(p.numel() for tower in (encoder.vision, encoder.text) for p in tower.parameters())
    return {
        "passed": True, "input_images": "synthetic native224 RGB, not LIBERO rollout",
        "pretrained_weights_loaded": True, "frozen_parameters": frozen,
        "frozen_parameters_M": frozen / 1e6, "device": device, "precision": precision,
        "instructions_checked": 40, "token_lengths": {"min": min(lengths), "max": max(lengths)},
        "repeat_encoding_exact": True, "encoders_have_no_gradients": True,
    }


def main():
    """Write an auditable engineering report and an explicitly untrained PPO file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument("--tokenizer-directory", type=Path)
    parser.add_argument("--instruction-csv", type=Path,
                        default=Path("doc/final_report/libero40_language_lengths/instructions.csv"))
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args()
    if bool(args.model_directory) != bool(args.tokenizer_directory):
        parser.error("Pass both model and tokenizer directories for the real-encoder check")
    result = check_policy(args.output, args.device)
    result["encoder"] = {"checked": False}
    if args.model_directory:
        result["encoder"] = check_encoder(args.model_directory, args.tokenizer_directory,
                                          args.instruction_csv, args.device, args.precision)
    root = Path(__file__).resolve().parents[1]
    result["source_sha256"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("src/rl_project/multimodal_policy.py", "src/rl_project/multimodal_encoder.py",
                     "scripts/check_multimodal_architecture.py")
    }
    result["base_git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
