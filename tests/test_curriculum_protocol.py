"""Prevent curriculum experiments from silently changing task or PPO semantics."""
import copy
import json
import pytest
from rl_project.curriculum_train import check_protocol
from rl_project.paths import ROOT


def configs():
    return [json.loads((ROOT/name).read_text()) for name in
            ('configs/native-5090/grasp-pose/formal.json','configs/native-5090/curriculum/formal.json')]


def test_frozen_formal_and_real_horizon_smoke():
    control,formal=configs();check_protocol(control,formal)
    smoke=json.loads((ROOT/'configs/native-5090/curriculum/smoke.json').read_text())
    check_protocol(control,smoke,True)
    assert smoke['horizon']==250


@pytest.mark.parametrize('path,value',[
    (('reward',),'original_sparse'),(('horizon',),450),(('steps',),2007040),
    (('eval_state_ids',),list(range(30))), (('seeds',),[701,702]),
    (('ppo_parameters','gamma'),.98),(('ppo_parameters','target_kl'),None),
    (('curriculum','validation_prefix_steps'),200),
    (('curriculum','filter_failed_teacher_states'),True),
    (('curriculum','teacher_actions_in_ppo_rollout'),True),
    (('curriculum','physical_horizon_includes_prefix'),False),
    (('curriculum','original_start_probability_before_final_stage'),0.),
    (('curriculum','prefix_steps'),[200,160,100,40,40]),
])
def test_reject_confound_or_assisted_evaluation(path,value):
    control,treatment=configs();treatment=copy.deepcopy(treatment);target=treatment
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    with pytest.raises(ValueError):check_protocol(control,treatment)
