"""Audit actual BC checkpoints and separated demonstration/PPO accounting."""
import csv
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.bc_initialize import ObservationSpaceEnv,load_data,value_head_hash


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_bc_run(run,config,seed):
    spec=config['bc_initialization'];info=json.loads((run/'bc_initialization.json').read_text())
    for name,expected in [('bc_initialize.py',spec['source_sha256']),('bc_audit.py',spec['audit_source_sha256']),('grasp_pose_train.py',spec['parent_trainer_sha256'])]:
        if digest(run/'source'/name)!=expected:raise ValueError('BC source snapshot differs')
    if (info['gradient_steps']!=spec['gradient_steps'] or info['batch_size']!=spec['batch_size']
            or info['training_samples']!=spec['selected_transitions'] or info['development_samples']!=0
            or info['selected_state_ids']!=spec['selected_state_ids'] or info['source_dataset_sha256']!=spec['dataset_summary_sha256']
            or info['ppo_transitions']!=0 or not info['value_heads_unchanged'] or not info['ppo_optimizer_empty']
            or info['model_sha256']!=digest(run/'bc_model.zip') or info['normalization_sha256']!=digest(run/'bc_vecnormalize.pkl')
            or info['validation_sha256']!=digest(run/'bc_validation.csv')):raise ValueError('BC ledger or checkpoints differ')
    bc=PPO.load(run/'bc_model.zip',device='cpu')
    with (run/'bc_vecnormalize.pkl').open('rb') as stream:norm=pickle.load(stream)
    if (bc.num_timesteps!=0 or bc._n_updates!=0 or bc.seed!=seed or bc.n_envs!=config['envs']
            or bc.policy.optimizer.state or sum(p.numel() for p in bc.policy.parameters())!=997711
            or norm.training or norm.norm_reward or set(norm.obs_rms)!={'state'}):raise ValueError('Actual BC checkpoint is not a pure initialization')
    state_data=load_data(ROOT/spec['dataset_root'],spec['selected_state_ids'])['state']
    expected=RunningMeanStd(shape=(8,));expected.update(state_data)
    for field in ('mean','var','count'):
        if not np.array_equal(getattr(norm.obs_rms['state'],field),getattr(expected,field)):
            raise ValueError('BC normalization used data outside the selected action-before observations')
    initial_env=VecNormalize(DummyVecEnv([ObservationSpaceEnv]),norm_reward=False,norm_obs_keys=['state'])
    try:
        fresh=PPO('MultiInputPolicy',initial_env,**dict(config['ppo_parameters'],seed=seed,device='cpu'))
        if value_head_hash(fresh.policy)!=value_head_hash(bc.policy) or value_head_hash(bc.policy)!=info['initial_critic_heads_sha256']:
            raise ValueError('BC updated independent critic heads')
    finally:initial_env.close()
    std=bc.policy.log_std.detach().exp().cpu().numpy()
    if np.any(std<spec['action_std_min']-1e-7) or np.any(std>spec['action_std_max']+1e-7) or not np.allclose(std,info['action_std'],rtol=0,atol=1e-7):
        raise ValueError('BC action distribution differs')
    optimizer=torch.load(run/'bc_optimizer.pt',map_location='cpu',weights_only=False)
    if not optimizer['state'] or {int(v['step']) for v in optimizer['state'].values()}!={spec['gradient_steps']}:
        raise ValueError('Actual supervised optimizer step count differs')
    final=PPO.load(run/'final_model.zip',device='cpu')
    updates=json.loads((run/'optimizer_steps.json').read_text())
    if (final.num_timesteps!=config['steps'] or not final.policy.optimizer.state
            or {int(v['step']) for v in final.policy.optimizer.state.values()}!={updates['optimizer_steps']}):
        raise ValueError('BC updates leaked into PPO optimizer or counters')
    with (run/'final_vecnormalize.pkl').open('rb') as stream:final_norm=pickle.load(stream)
    count=float(final_norm.obs_rms['state'].count)
    if not np.isclose(count,spec['selected_transitions']+config['steps']+config['envs']+1e-4,rtol=0,atol=1e-6):
        raise ValueError('Final normalization does not reconcile demonstration and PPO observations')
    rows=list(csv.DictReader((run/'bc_validation.csv').open()))
    if (len(rows)!=10 or [int(r['initial_state_id']) for r in rows]!=config['eval_state_ids']
            or any(int(r['step'])!=0 or float(r['return'])!=float(r['success']) for r in rows)):
        raise ValueError('Incomplete original-state BC-only evaluation')
    return dict(verified=True,supervised_gradient_steps=spec['gradient_steps'],demonstration_transitions=spec['selected_transitions'],
        ppo_transitions=config['steps'],bc_success_rate=sum(float(r['success']) for r in rows)/len(rows),
        bc_model_sha256=info['model_sha256'],bc_normalization_sha256=info['normalization_sha256'],
        initial_action_std=std.tolist(),bc_seconds=info['seconds'],final_norm_observation_count=count)
