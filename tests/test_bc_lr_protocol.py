"""Reject confounding changes or altered initializer data in the rate study."""
import copy
import json
import pytest
from rl_project.paths import ROOT
from rl_project.bc_lr_train import check_protocol,validate_config


def configs():
    return [json.loads((ROOT/name).read_text()) for name in
        ('configs/native-5090/bc-initialization/formal.json','configs/native-5090/bc-learning-rate/formal.json')]


def test_only_rate_changes_and_initialization_is_reused():
    control,formal=configs();validate_config(formal);check_protocol(control,formal)
    smoke=json.loads((ROOT/'configs/native-5090/bc-learning-rate/smoke.json').read_text())
    validate_config(smoke);check_protocol(control,smoke,True)
    assert formal['bc_initialization']==control['bc_initialization']
    assert formal['bc_reuse']['new_supervised_updates']==smoke['bc_reuse']['new_supervised_updates']==0
    assert smoke['horizon']==250 and smoke['steps']==2048
    assert formal['bc_reuse']['source_runs']=='outputs/bc_initialization/formal/runs'
    assert formal['learning_rate']==formal['ppo_parameters']['learning_rate']==3e-5


@pytest.mark.parametrize('path,value',[
    (('steps',),200704),(('horizon',),8),(('envs',),8),(('seeds',),[701]),
    (('eval_state_ids',),list(range(40,50))),(('reward',),'original_sparse'),(('observation_mode',),'proprio8'),
    (('learning_rate',),3e-4),(('ppo_parameters','learning_rate'),3e-4),
    (('ppo_parameters','target_kl'),None),(('ppo_parameters','vf_coef'),0.),(('ppo_parameters','n_epochs'),1),
    (('bc_initialization','selected_state_ids'),list(range(30,40))),
    (('bc_initialization','action_std_min'),.01),(('bc_initialization','gradient_steps'),50000),
    (('bc_reuse','new_supervised_updates'),10000),
    (('bc_reuse','source_runs'),'outputs/grasp_pose/formal/runs'),
    (('bc_reuse','seeds','701','files_sha256','bc_model.zip'),'0'*64),
    (('bc_reuse','seeds','701','files_sha256','bc_vecnormalize.pkl'),'0'*64),
    (('bc_reuse','seeds','701','policy_tensor_sha256'),'0'*64),
])
def test_reject_changed_condition_or_initializer(path,value):
    control,treatment=configs();treatment=copy.deepcopy(treatment);target=treatment
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    with pytest.raises(ValueError):check_protocol(control,treatment)
