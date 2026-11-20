"""Reject data leakage and algorithm changes hidden in BC initialization."""
import copy
import json
import pytest
from rl_project.paths import ROOT
from rl_project.bc_train import check_protocol,validate_config


def configs():
    return [json.loads((ROOT/name).read_text()) for name in
        ('configs/native-5090/grasp-pose/formal.json','configs/native-5090/bc-initialization/formal.json')]


def test_formal_and_engineering_keep_original_horizon_and_full_bc():
    control,formal=configs();validate_config(formal);check_protocol(control,formal)
    smoke=json.loads((ROOT/'configs/native-5090/bc-initialization/smoke.json').read_text())
    validate_config(smoke);check_protocol(control,smoke,True)
    assert smoke['horizon']==250 and smoke['steps']==2048
    assert smoke['bc_initialization']['gradient_steps']==formal['bc_initialization']['gradient_steps']==10000


@pytest.mark.parametrize('path,value',[
    (('steps',),200704),(('horizon',),8),(('seeds',),[701]),(('eval_state_ids',),list(range(40,50))),
    (('reward',),'original_sparse'),(('observation_mode',),'proprio8'),
    (('ppo_parameters','learning_rate'),.001),(('ppo_parameters','target_kl'),None),
    (('bc_initialization','selected_state_ids'),list(range(30,40))),
    (('bc_initialization','selected_state_ids'),list(range(30))),
    (('bc_initialization','gradient_steps'),50000),(('bc_initialization','action_std_min'),.01),
    (('bc_initialization','development_state_ids'),[30]),
    (('bc_initialization','ppo_optimizer'),'resume BC Adam'),
    (('bc_initialization','observation_normalization'),'fit validation observations'),
])
def test_reject_confound_or_leakage(path,value):
    control,treatment=configs();treatment=copy.deepcopy(treatment);target=treatment
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    with pytest.raises(ValueError):check_protocol(control,treatment)
