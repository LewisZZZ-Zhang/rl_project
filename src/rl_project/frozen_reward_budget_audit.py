"""Prove a longer run reproduces the actual completed M19 frozen-vision sparse-reward prefix."""
import csv
import json
import pickle
from stable_baselines3 import PPO
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require
from rl_project.bc_initialize import tensor_hash
from rl_project.budget_prefix import exact


def rows(path):
    """Read monitor or validation CSV while excluding monitor metadata comments."""
    with path.open() as f:return list(csv.DictReader(line for line in f if not line.startswith('#')))


def compare_rows(left,right,fields,tolerance=1e-7):
    """Compare the selected physical/evaluation fields with explicit numeric tolerance."""
    require(len(left)==len(right),'Different prefix CSV row count')
    for x,y in zip(left,right):
        for key in fields:
            if key=='is_success':require(x[key]==y[key],'Different native success')
            else:require(abs(float(x[key])-float(y[key]))<=tolerance,'Different prefix CSV field: '+key)
    return len(left)


def audit_prefix(run,config,seed):
    """Verify parameters, Adam, observations, RMS, logs and RNG-preserving capture."""
    spec=config['budget_extension'];reference=ROOT/spec['prefix_runs']/f'seed{seed}'
    prefix=run/'post_update_prefix';info=read(prefix/'capture.json')
    parent=read(reference/'manifest.json');manifest=read(run/'manifest.json')
    require(parent['config']==read(ROOT/spec['parent_config']) and not parent['project_dirty']
            and read(reference/'complete.json')['timesteps']==spec['prefix_steps']
            and manifest['config']==config and read(prefix/'manifest.json')==manifest,
            'Wrong parent or prefix provenance')
    for name,expected in info['files_sha256'].items():require(digest(prefix/name)==expected,'Changed prefix capture: '+name)
    require(set(info['files_sha256'])=={p.name for p in prefix.iterdir() if p.is_file()}-{'capture.json'},'Incomplete prefix hash coverage')
    for name,expected in [('budget_prefix.py',spec['capture_source_sha256']),('frozen_reward_budget_audit.py',spec['audit_source_sha256']),('frozen_reward_train.py',spec['parent_trainer_sha256'])]:
        require(digest(run/'source'/name)==expected,'Different boundary implementation: '+name)
    for name,expected in spec['parent_checkpoint_sha256'][str(seed)].items():
        require(digest(reference/name)==expected,'Bound parent checkpoint changed: '+name)
    old=PPO.load(reference/'final_model.zip',device='cpu');new=PPO.load(prefix/'latest_model.zip',device='cpu')
    require(exact(old.policy.state_dict(),new.policy.state_dict()),'Prefix policy tensors differ')
    require(exact(old.policy.optimizer.state_dict(),new.policy.optimizer.state_dict()),'Prefix Adam state differs')
    require(old.num_timesteps==new.num_timesteps==spec['prefix_steps']==info['steps']
            and old._n_updates==new._n_updates==info['sb3_epoch_counter']
            and old.bc_accounting==new.bc_accounting==info['auxiliary_accounting']
            and old.bc_coefficient==new.bc_coefficient==.1
            and tensor_hash(new.policy.state_dict())==info['policy_tensor_sha256'], 'Prefix counters or auxiliary ledger differ')
    for key in ('_last_obs','_last_original_obs','_last_episode_starts'):
        require(exact(getattr(old,key),getattr(new,key)),'Prefix learner observation differs: '+key)
    with (reference/'final_vecnormalize.pkl').open('rb') as f:a=pickle.load(f)
    with (prefix/'latest_vecnormalize.pkl').open('rb') as f:b=pickle.load(f)
    require(exact(vars(a.obs_rms['state']),vars(b.obs_rms['state'])) and exact(vars(a.ret_rms),vars(b.ret_rms)),
            'Prefix observation or return RMS differs')
    for key in ('norm_obs','norm_reward','clip_obs','clip_reward','gamma','epsilon','norm_obs_keys','training'):
        require(key in vars(a) and key in vars(b) and exact(vars(a)[key],vars(b)[key]),'Prefix normalization mode/state differs: '+key)
    # SB3 deliberately removes transient per-environment returns when serializing.
    # Their running mean/variance/count (ret_rms) are checked above.
    require('returns' not in vars(a) and 'returns' not in vars(b),'Unexpected persisted transient returns')
    require(info['rng_unchanged'] and info['demonstration_rng_unchanged'] and info['extra_simulator_steps']==0
            and info['normalization_count']==float(a.obs_rms['state'].count), 'Boundary capture affected the learning process')
    # Only the parent's final, post-update evaluation is absent from the live prefix.
    # The new capture does not evaluate, avoiding any additional interaction in training.
    values=rows(reference/'validation.csv');last=max(int(x['evaluation']) for x in values)
    nval=compare_rows([r for r in values if int(r['evaluation'])!=last],rows(prefix/'validation.csv'),
        ('evaluation','step','episode','return','success','goal_gap','initial_state_id'))
    nepisodes=sum(compare_rows(rows(reference/f'train_{i}.monitor.csv'),rows(prefix/f'train_{i}.monitor.csv'),
        ('r','l','is_success','goal_gap','native_return'),1e-6) for i in range(config['envs']))
    require((reference/'auxiliary_batches.jsonl').read_bytes()==(prefix/'auxiliary_batches.jsonl').read_bytes(),
            'Prefix demonstration losses, normalizations or sampling sequence differ')
    return dict(verified=True,seed=seed,prefix_steps=spec['prefix_steps'],policy_parameters_exact=True,
        maximum_parameter_difference=0,optimizer_state_exact=True,observation_and_return_normalization_exact=True,
        last_learner_observation_exact=True,auxiliary_batch_log_exact=True,
        validation_rows_matched=nval,training_episodes_matched=nepisodes,
        actual_prefix_optimizer_steps=old.bc_accounting['auxiliary_minibatches'],
        prefix_capture_sha256=digest(prefix/'capture.json'),parent_model_sha256=digest(reference/'final_model.zip'),
        parent_normalization_sha256=digest(reference/'final_vecnormalize.pkl'),
        prefix_model_sha256=digest(prefix/'latest_model.zip'),prefix_normalization_sha256=digest(prefix/'latest_vecnormalize.pkl'),
        note='Exact checkpoint and training prefix; the extra parent final evaluation is checked separately from training.')
