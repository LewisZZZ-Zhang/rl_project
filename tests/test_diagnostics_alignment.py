"""Check SB3's delayed ordinary logs and timestamp-free final diagnostics."""

import pandas as pd
import pytest

from rl_project.diagnostics import METRICS, optimizer_trace


def test_final_update_is_retained_and_steps_are_aligned():
    """The final row is real evidence even without a repeated time column."""
    frame = pd.DataFrame({"time/total_timesteps": [2048, 3072, float("nan")],
                          "train/n_updates": [10, 20, 30],
                          **{name: [0.1, 0.2, 0.9] for name in METRICS}})
    manifest = {"ppo": {"n_epochs": 10, "n_steps": 256}, "args": {"envs": 4}}
    result = optimizer_trace(frame, manifest, 3072)
    assert list(result.optimizer_environment_steps) == [1024, 2048, 3072]
    assert result["train/approx_kl"].iloc[-1] == 0.9
    assert pd.isna(result["time/total_timesteps"].iloc[-1])
    with pytest.raises(ValueError, match="completed budget"):
        optimizer_trace(frame.iloc[:-1], manifest, 3072)
