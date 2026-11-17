"""Ensure automation cannot replace state feasibility with seed stability."""

import copy
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
validate_gate = runpy.run_path(str(ROOT / "scripts/continue_ladder_visual.py"))["validate_gate"]


def protocols():
    state = json.loads((ROOT / "configs/ladder-open-drawer-proprio-long.json").read_text())
    visual = json.loads((ROOT / "configs/ladder-open-drawer-visual-long.json").read_text())
    summary = {"config": copy.deepcopy(state), "observed_feasible": False,
               "feasibility_evidence": [], "stable_pass": False}
    return summary, state, visual


def test_only_no_feasibility_long_stage_is_eligible():
    summary, state, visual = protocols()
    validate_gate(summary, state, visual)
    summary["observed_feasible"] = True
    with pytest.raises(ValueError, match="gate"):
        validate_gate(summary, state, visual)


@pytest.mark.parametrize("key,value", [("seeds", [991, 992, 993]), ("steps", 200704),
                                      ("horizon", 8), ("reward", "dense")])
def test_unmatched_visual_protocol_rejected(key, value):
    summary, state, visual = protocols()
    visual[key] = value
    with pytest.raises(ValueError, match="matched"):
        validate_gate(summary, state, visual)


def test_short_budget_cannot_trigger_visual():
    summary, state, visual = protocols()
    state["steps"] = visual["steps"] = summary["config"]["steps"] = 200704
    with pytest.raises(ValueError, match="long state"):
        validate_gate(summary, state, visual)
