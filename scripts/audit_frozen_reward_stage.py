"""Audit shared-BC reward experiments and shaped engineering equivalence."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from stable_baselines3.common.running_mean_std import RunningMeanStd
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require,load_demonstrations,learner_parameters
from rl_project.frozen_reward_train import validate_config
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.bc_initialize import tensor_hash,value_head_hash


def final_rows(path,step):
    rows=list(csv.DictReader(path.open()));groups={}
    for row in rows:groups.setdefault(int(row['evaluation']),[]).append(row)
    for group in groups.values():
        require(len(group)==10 and [int(r['initial_state_id']) for r in group]==list(range(30,40)),'Incomplete validation coverage')
        require(all(float(r['success']) in (0.,1.) and float(r['return'])==float(r['success']) for r in group),'Validation is not native success')
    final=groups[max(groups)];require(all(int(r['step'])==step for r in final),'Wrong primary checkpoint budget')
    return final


def audit_run(run,cfg,seed,data):
    reuse=read(run/'initialization_reuse.json');expected=cfg['bc_reuse']['seeds'][str(seed)]
    require(reuse['new_supervised_updates']==0 and reuse['inherited_supervised_updates']==10000
        and reuse['ppo_optimizer_empty'] and reuse['initial_policy_tensor_sha256']==expected['policy_tensor_sha256'],'Invalid reuse accounting')
    require(reuse['copied_files_sha256']==expected['files_sha256'],'Reuse manifest mismatch')
    for name,digest in expected['files_sha256'].items():require(sha(run/name)==digest,'Changed reused BC file: '+name)
    from rl_project.frozen_reward_train import compare_initialization_csv
    compare_initialization_csv(run/'bc_validation.csv',run/'bc_revalidation.csv')
    manifest=read(run/'manifest.json');require(manifest['config']==cfg and manifest['seed']==seed and not manifest['project_dirty'],'Dirty or mismatched run')
    for name,digest in cfg['source_sha256'].items():require(sha(run/'source'/name)==digest,'Saved training source mismatch')
    require(read(run/'complete.json')==dict(timesteps=cfg['steps'],new_initialization_updates=0,inherited_initialization_updates=10000),'Incomplete actual run')
    bc=AuxiliaryBCPPO.load(run/'bc_model.zip',device='cpu');final=AuxiliaryBCPPO.load(run/'final_model.zip',device='cpu')
    initial_norm=pickle.loads((run/'bc_vecnormalize.pkl').read_bytes());norm=pickle.loads((run/'final_vecnormalize.pkl').read_bytes())
    b=read(run/'bc_initialization.json');a=read(run/'auxiliary_accounting.json');o=read(run/'optimizer_steps.json')
    optimizer=torch.load(run/'bc_optimizer.pt',map_location='cpu',weights_only=True)
    require(bc.num_timesteps==bc._n_updates==0 and not bc.policy.optimizer.state and bc.seed==seed,'Invalid actual BC initialization')
    require(b['gradient_steps']==b['new_initialization_updates']==10000 and {int(v['step']) for v in optimizer['state'].values()}=={10000},'Actual BC optimizer budget differs')
    require(all(g['lr']==3e-4 and g['eps']==1e-5 for g in optimizer['param_groups']),'BC optimizer parameters differ')
    require(b['model_sha256']==sha(run/'bc_model.zip') and b['normalization_sha256']==sha(run/'bc_vecnormalize.pkl')
        and b['validation_sha256']==sha(run/'bc_validation.csv') and b['bc_policy_tensor_sha256']==tensor_hash(bc.policy.state_dict()),'BC artifact binding differs')
    require(b['bc_critic_heads_sha256']==b['initial_critic_heads_sha256']==value_head_hash(bc.policy),'BC critic head bookkeeping differs')
    expected=RunningMeanStd(shape=(8,));expected.update(data['state'])
    for key in ('mean','var','count'):require(np.array_equal(getattr(initial_norm.obs_rms['state'],key),getattr(expected,key)),'BC normalization differs from exact selected states')
    require(initial_norm.norm_obs_keys==norm.norm_obs_keys==['state'] and not initial_norm.norm_reward and not norm.norm_reward,'Unexpected observation/reward normalization')
    require(initial_norm.observation_space['agentview'].shape==norm.observation_space['agentview'].shape==(3,224,224),'Normalizer saved wrong raw camera interface')
    require(final.num_timesteps==cfg['steps'] and final.seed==seed and final.n_envs==4 and final.bc_coefficient==.1,'Wrong actual PPO model')
    params=learner_parameters(seed)
    for name,expected_value in params.items():
        actual=getattr(final,name)
        if name=='device':actual=str(actual)
        if callable(actual):actual=actual(1.)
        # Loading on CPU intentionally changes only the device, not the training protocol.
        if name=='device':require(actual=='cpu','Audit not on CPU')
        else:require(actual==expected_value,'Actual PPO setting changed: '+name)
    for model in (bc,final):
        require(sum(p.numel() for p in model.policy.parameters())==829455 and model.observation_space['agentview'].shape==(3072,)
            and model.observation_space['state'].shape==(8,) and model.action_space.shape==(7,),'Actual model interface differs')
    count=a['joint_optimizer_steps'];require(count==o['optimizer_steps']==a['auxiliary_minibatches']>0,'Incorrect joint step ledger')
    require({int(v['step']) for v in final.policy.optimizer.state.values()}=={count},'Actual final Adam counts differ')
    require(final._n_updates==o['sb3_epoch_counter'] and o['observed_learning_rates']==[3e-5]
        and all(g['lr']==3e-5 for g in final.policy.optimizer.param_groups),'Actual rate or epoch count differs')
    logs=[json.loads(line) for line in (run/'auxiliary_batches.jsonl').read_text().splitlines()]
    require(len(logs)==count and a['auxiliary_log_sha256']==sha(run/'auxiliary_batches.jsonl'),'Missing auxiliary log')
    rng=np.random.default_rng(200000+seed);digest=hashlib.sha256();group_counts={}
    for index,row in enumerate(logs,1):
        raw=rng.integers(6369,size=256).astype('<i4').tobytes();digest.update(raw);step=row['ppo_timesteps'];group_counts[step]=group_counts.get(step,0)+1
        require(row['auxiliary_minibatch']==index and row['coefficient']==.1 and row['batch_indices_sha256']==hashlib.sha256(raw).hexdigest()
            and row['cumulative_indices_sha256']==digest.hexdigest() and np.isfinite(row['nll']) and abs(row['weighted_nll']-.1*row['nll'])<1e-5,'Actual auxiliary sampling differs')
        require(step%1024==0 and 0<step<=cfg['steps'] and abs(row['norm_count']-(6369.0001+4+step))<1e-7,'Auxiliary update/normalization alignment differs')
    require(set(group_counts)==set(range(1024,cfg['steps']+1,1024)) and all(n<=40 for n in group_counts.values()),'Missing or excessive rollout optimizer groups')
    require(a['indices_sha256']==digest.hexdigest() and a['sample_exposures']==256*count and a['new_initialization_updates']==0 and a['inherited_initialization_updates']==10000
        and a['ppo_transitions']==cfg['steps'] and final.bc_accounting['indices_sha256']==digest.hexdigest(),'Actual model auxiliary state differs')
    require(abs(float(norm.obs_rms['state'].count)-(6369.0001+4+cfg['steps']))<1e-7,'Actual final normalization count differs')
    encoder=read(run/'encoder_checks.json')
    require(encoder['weights_and_buffers_unchanged'] and encoder['no_encoder_optimizer_parameters'] and encoder['no_encoder_gradients']
        and encoder['weights_sha256']==cfg['visual_input_contract']['visual_representation']['expected_encoder_weight_sha256'],'Missing frozen backbone evidence')
    primary=final_rows(run/'validation.csv',cfg['steps']);bc_rows=final_rows(run/'bc_validation.csv',0)
    episodes=[]
    for i in range(4):
        with (run/f'train_{i}.monitor.csv').open() as f:values=list(csv.DictReader(line for line in f if not line.startswith('#')))

        if cfg['reward_mode']=='sparse':
            require(all(float(r['r'])==float(r['native_return'])==float(r['is_success']=='True') for r in values),'Training reward contains shaping')
        used=sum(int(r['l']) for r in values);require(0<=cfg['steps']//4-used<250,'Incomplete monitor history');episodes.extend(values)
    if cfg['engineering_smoke'] and cfg['reward_mode']=='shaped':
        verify_shaped_equivalence(run,ROOT/cfg['bc_reuse']['source_runs']/f'seed{seed}')
    return dict(seed=seed,ppo_steps=final.num_timesteps,bc_initialization_updates=0,inherited_initialization_updates=10000,policy_parameters=829455,
        success_rate=statistics.mean(float(r['success']) for r in primary),bc_success_rate=statistics.mean(float(r['success']) for r in bc_rows),
        training_episodes=len(episodes),training_successes=sum(r['is_success']=='True' for r in episodes),
        auxiliary_optimizer_steps=count,auxiliary_sample_exposures=256*count,indices_sha256=digest.hexdigest(),
        auxiliary_sampling_verified=True,encoder_frozen=True,initial_norm_count=float(initial_norm.obs_rms['state'].count),
        final_norm_count=float(norm.obs_rms['state'].count),parameter_sha256=tensor_hash(final.policy.state_dict()),
        checkpoint_sha256={name:sha(run/name) for name in ('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt','final_model.zip','final_vecnormalize.pkl')})


def equal_nested(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal_nested(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_nested(x,y) for x,y in zip(a,b))
    return a==b


def verify_shaped_equivalence(run,source):
    a=AuxiliaryBCPPO.load(run/'final_model.zip',device='cpu');b=AuxiliaryBCPPO.load(source/'final_model.zip',device='cpu')
    require(equal_nested(a.policy.state_dict(),b.policy.state_dict()),'Shaped control parameters diverged')
    require(equal_nested(a.policy.optimizer.state_dict(),b.policy.optimizer.state_dict()),'Shaped control Adam diverged')
    require((a.num_timesteps,a._n_updates,a.bc_accounting)==(b.num_timesteps,b._n_updates,b.bc_accounting),'Shaped counters diverged')
    x=pickle.loads((run/'final_vecnormalize.pkl').read_bytes());y=pickle.loads((source/'final_vecnormalize.pkl').read_bytes())
    for attr in ('mean','var','count'):
        require(equal_nested(getattr(x.obs_rms['state'],attr),getattr(y.obs_rms['state'],attr)),'State RMS diverged')
        require(equal_nested(getattr(x.ret_rms,attr),getattr(y.ret_rms,attr)),'Return RMS diverged')
    # VecNormalize.__getstate__ intentionally removes live per-env returns.
    # Compare persisted ret_rms above; do not query detached wrapper fallback.
    require('returns' not in vars(x) and 'returns' not in vars(y),'Unexpected serialized return accumulator')
    for name in ('validation.csv',*[f'train_{i}.monitor.csv' for i in range(4)]):
        def rows(path):
            with path.open() as stream:return [{k:v for k,v in row.items() if k!='t'} for row in csv.DictReader(line for line in stream if not line.startswith('#'))]
        require(rows(run/name)==rows(source/name),'Shaped trajectories or validation diverged: '+name)
    require((run/'auxiliary_batches.jsonl').read_bytes()==(source/'auxiliary_batches.jsonl').read_bytes(),'Shaped auxiliary sampling or gradients diverged')
    (run/'shaped_equivalence.json').write_text(json.dumps(dict(passed=True,source=str(source),
        policy_parameters_exact=True,adam_state_exact=True,state_and_return_rms_exact=True,
        vector_returns_not_serialized=True,episode_traces_exact=True,all_validation_exact=True,auxiliary_log_exact=True,new_initialization_updates=0),indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.config);validate_config(cfg);status=read(a.stage/'status.json')
    require(status['phase']=='complete' and all(r['exit_code']==0 for r in status['jobs']),'Require successful engineering training stage')
    torch.set_num_threads(1);data=load_demonstrations(cfg['visual_input_contract']);rows=[audit_run(a.stage/'runs'/f'seed{s}',cfg,s,data) for s in cfg['seeds']]
    a.output.mkdir(parents=True,exist_ok=False);result=dict(passed=True,engineering_only=cfg['engineering_smoke'],config=cfg,seeds=rows,
        mean_success_rate=statistics.mean(r['success_rate'] for r in rows),ppo_transitions=sum(r['ppo_steps'] for r in rows),
        new_bc_initialization_updates=sum(r['bc_initialization_updates'] for r in rows),
        shaped_equivalence_verified=cfg['engineering_smoke'] and cfg['reward_mode']=='shaped',source_sha256=sha(Path(__file__)),verified_at=time.time(),
        limitations=['Training-stage audit only; pure-BC matching, independent replays and video gate are still required.'])
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('config','seeds')}))


if __name__=='__main__':main()
