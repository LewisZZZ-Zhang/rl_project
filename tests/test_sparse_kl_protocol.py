"""Reject confounds in the missing sparse-reward plus KL drawer comparison."""
import ast
import copy
import json
import pytest
from rl_project.paths import ROOT
from rl_project.sparse_kl_train import check_controls


def controls():
    shaped = json.loads((ROOT / 'configs/native-5090/kl-drawer/formal.json').read_text())
    sparse = json.loads((ROOT / 'configs/native-5090/rebaseline/ladder-open-drawer-visual-long.json').read_text())
    a = [dict(seed=s, ppo=dict(shaped['ppo_parameters'], seed=s)) for s in shaped['seeds']]
    b = copy.deepcopy(a)
    for manifest in b:
        manifest['ppo'].pop('target_kl')
    return shaped, sparse, a, b


def test_completed_controls_define_same_learner_except_kl():
    shaped, sparse, a, b = controls()
    assert check_controls(shaped, sparse, a, b) == shaped['ppo_parameters']


@pytest.mark.parametrize('key,value', [
    ('horizon', 500), ('steps', 200704), ('eval_state_ids', list(range(40,50))),
    ('observation_mode', 'proprio8'), ('reward', 'drawer_reach_pull_potential_v1'),
])
def test_reject_different_sparse_control(key, value):
    shaped, sparse, a, b = controls()
    sparse[key] = value
    with pytest.raises(ValueError):
        check_controls(shaped, sparse, a, b)


@pytest.mark.parametrize('key,value', [
    ('learning_rate', .003), ('gamma', .98), ('target_kl', .02), ('seed', 999),
])
def test_reject_one_seed_parameter_confound(key, value):
    shaped, sparse, a, b = controls()
    b[1]['ppo'][key] = value
    with pytest.raises(ValueError):
        check_controls(shaped, sparse, a, b)


def test_reject_missing_seed():
    shaped, sparse, a, b = controls()
    with pytest.raises(ValueError):
        check_controls(shaped, sparse, a, b[:-1])


def test_learner_body_preserves_control_update_and_evaluation():
    # The new entry point changes configuration validation, not the PPO loop.
    def main_ast(name):
        tree = ast.parse((ROOT / 'src/rl_project' / name).read_text())
        return ast.dump(next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main'))
    assert main_ast('sparse_kl_train.py') == main_ast('kl_train.py')
