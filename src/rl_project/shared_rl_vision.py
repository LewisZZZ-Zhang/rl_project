"""Expose native224 RL patch tokens without changing its audited encoding path."""
import numpy as np
import torch
from rl_project.frozen_bc_inputs import make_encoder


class SharedRLVision:
    def __init__(self):
        self.encoder = make_encoder()

    def encode_images(self, frames):
        frames = np.asarray(frames)
        captures = []

        def capture(module, args, result):
            captures.append(result.last_hidden_state.detach())

        handle = self.encoder.model.register_forward_hook(capture)
        try:
            pooled = self.encoder.encode_images(frames)
        finally:
            handle.remove()
        tokens = torch.cat(captures)[:len(frames)]
        assert tokens.shape == (len(frames),196,768)
        assert tokens.dtype == torch.bfloat16
        # The actor sees exactly the original output, without a second encoding.
        with torch.inference_mode():
            expected = torch.nn.functional.adaptive_avg_pool2d(
                tokens.transpose(1,2).reshape(-1,768,14,14),(2,2)).flatten(1).float().cpu().numpy()
        if not np.array_equal(expected, pooled):
            raise ValueError('Shared token pooling differs from the original RL encoder')
        return tokens.cpu(), pooled
