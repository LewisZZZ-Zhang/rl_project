"""Check the statistical meaning of the study's uncertainty bands."""

import math

import pandas as pd
import pytest

from rl_project.aggregate import summarize_seeds


def test_sample_sd_is_across_training_seeds():
    """Five independent seed estimates have a known mean and sample SD."""
    frame = pd.DataFrame({"seed": [101, 102, 103, 104, 105], "step": [100] * 5,
                          "success_rate": [0, 0.25, 0.5, 0.75, 1]})
    result = summarize_seeds(frame, "success_rate").loc[100]
    assert result["mean"] == pytest.approx(0.5)
    assert result["std"] == pytest.approx(math.sqrt(0.625 / 4))
    assert result["count"] == 5
