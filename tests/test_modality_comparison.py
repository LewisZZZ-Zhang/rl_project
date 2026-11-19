"""Protect matching, final-checkpoint selection and paired validation outcomes."""

import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
module = runpy.run_path(str(ROOT / "scripts/compare_ladder_modalities.py"))


def configs():
    return [json.loads((ROOT / f"configs/ladder-open-drawer-{mode}-long.json").read_text())
            for mode in ("proprio", "visual")]


def test_frozen_state_and_visual_configs_match():
    module["validate_pair"](*configs())


@pytest.mark.parametrize("key,value", [("task", "place_bowl"), ("seeds", [701, 702, 703]),
    ("steps", 200704), ("reward", "dense"), ("horizon", 8), ("eval_state_ids", list(range(40, 50)))])
def test_protocol_mismatch_cannot_be_reported_as_paired(key, value):
    state, visual = configs(); visual[key] = value
    with pytest.raises(ValueError, match="matched"):
        module["validate_pair"](state, visual)


def test_code_changes_are_not_hidden_by_modality_difference():
    state, visual = configs()
    visual["fingerprint"]["extension_sha256"]["ladder_env.py"] = "changed"
    with pytest.raises(ValueError, match="fingerprints"):
        module["validate_pair"](state, visual)


def test_native_lineage_can_differ_but_actual_trainer_must_match():
    state, visual = configs()
    for index, config in enumerate((state, visual)):
        config.update(source_config=f"source{index}.json", source_config_sha256=str(index),
                      source_fingerprint={"historical": index}, native_source_sha256="same")
    module["validate_pair"](state, visual)
    visual["native_source_sha256"] = "different"
    with pytest.raises(ValueError, match="matched"):
        module["validate_pair"](state, visual)


def test_end_of_budget_uses_last_update_even_if_score_is_worse():
    early = {"seed": 601, "step": 1003520, "evaluation": 10, "success_rate": 1.0}
    final = dict(early, evaluation=11, success_rate=0.2)
    assert module["collapse_curves"]([final, early])[(601, 1003520)] == final


def test_pairing_uses_seed_and_initial_state_not_row_order():
    rows = module["pair_outcomes"]({(602, 30): 1., (601, 31): 0.}, {(601, 31): 1., (602, 30): 0.})
    assert [(r["seed"], r["initial_state_id"], r["visual_minus_state"]) for r in rows] == [
        (601, 31, 1.), (602, 30, -1.)]


def test_unpaired_states_or_nonbinary_success_are_rejected():
    with pytest.raises(ValueError, match="pairs"):
        module["pair_outcomes"]({(601, 30): 0.}, {(601, 31): 0.})
    with pytest.raises(ValueError, match="binary"):
        module["pair_outcomes"]({(601, 30): 0.}, {(601, 30): float("nan")})
