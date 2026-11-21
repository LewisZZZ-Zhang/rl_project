"""Run and independently audit all three sample-matched BC continuations."""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
import statistics
import sys
import numpy as np
from stable_baselines3 import PPO
from rl_project.bc_initialize import value_head_hash
from rl_project.bc_lr_train import read,digest,require
from rl_project.frozen_reward_budget_train import validate_config
from run_visual_pilots import run_seed_jobs


def audit_control(run,treatment):
    """Verify actual BC model, frozen RMS and every treatment-matched sample batch."""
    info=read(run/'continuation_accounting.json');manifest=read(run/'manifest.json')
    target=read(treatment/'auxiliary_accounting.json');seed=manifest['seed'];count=target['auxiliary_minibatches']
    model=PPO.load(run/'final_model.zip',device='cpu');original=PPO.load(run/'bc_model.zip',device='cpu')
    require(manifest['matched_auxiliary_accounting_sha256']==digest(treatment/'auxiliary_accounting.json')
        and manifest['matched_treatment_model_sha256']==digest(treatment/'final_model.zip')
        and model.num_timesteps==model._n_updates==0 and model.seed==seed
        and model.learning_rate==3e-5 and model.lr_schedule(1.)==3e-5
        and all(g['lr']==3e-5 for g in model.policy.optimizer.param_groups)
        and value_head_hash(model.policy)==value_head_hash(original.policy)
        and {int(v['step']) for v in model.policy.optimizer.state.values()}=={count},'Actual pure BC checkpoint differs')
    with (run/'bc_vecnormalize.pkl').open('rb') as f:a=pickle.load(f)
    with (run/'final_vecnormalize.pkl').open('rb') as f:b=pickle.load(f)
    for key in ('mean','var','count'):
        require(np.array_equal(getattr(a.obs_rms['state'],key),getattr(b.obs_rms['state'],key)),'Pure BC normalization drifted')
    require(not b.training and not b.norm_reward and b.norm_obs_keys==['state'],'Pure BC normalization mode differs')
    left=[json.loads(x) for x in (run/'auxiliary_batches.jsonl').read_text().splitlines()]
    right=[json.loads(x) for x in (treatment/'auxiliary_batches.jsonl').read_text().splitlines()]
    require(len(left)==len(right)==count,'Unmatched auxiliary counts')
    for index,(x,y) in enumerate(zip(left,right),1):
        require(x['auxiliary_minibatch']==y['auxiliary_minibatch']==index
            and x['batch_indices_sha256']==y['batch_indices_sha256']
            and x['cumulative_indices_sha256']==y['cumulative_indices_sha256']
            and x['ppo_timesteps']==0 and x['coefficient']==.1
            and np.isclose(x['norm_count'],6369.0001,rtol=0,atol=1e-7)
            and np.isfinite(x['nll']) and np.isclose(x['weighted_nll'],.1*x['nll'],rtol=1e-6,atol=1e-6),
            'Pure BC sample order, normalization or loss differs')
    require(info['indices_sha256']==target['indices_sha256'] and info['sample_exposures']==target['sample_exposures']
        and info['continuation_optimizer_steps']==count and info['ppo_transitions']==0
        and info['new_initialization_updates']==0 and info['inherited_initialization_updates']==10000
        and info['model_sha256']==digest(run/'final_model.zip')
        and info['normalization_sha256']==digest(run/'final_vecnormalize.pkl')
        and info['validation_sha256']==digest(run/'validation.csv')
        and info['auxiliary_log_sha256']==digest(run/'auxiliary_batches.jsonl')
        and model.bc_coefficient==.1 and model.bc_accounting['auxiliary_minibatches']==count
        and model.bc_accounting['indices_sha256']==target['indices_sha256'], 'Pure BC accounting differs')
    rows=list(csv.DictReader((run/'validation.csv').open()))
    require([int(r['initial_state_id']) for r in rows]==list(range(30,40))
        and all(float(r['return'])==float(r['success']) and int(r['step'])==0 for r in rows),'Incomplete pure BC evaluation')
    return dict(seed=seed,supervised_only=True,ppo_transitions=0,success_rate=statistics.mean(float(r['success']) for r in rows),
        actual_supervised_optimizer_steps=count,checkpoint_sha256={n:digest(run/n) for n in ('final_model.zip','final_vecnormalize.pkl')},
        continuation=info,independently_verified=True)


def main():
    """Run every planned pure-BC continuation and audit its full exposure ledger."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.stage=args.stage.resolve()
    cfg=read(args.stage/'audit/summary.json')['config'];validate_config(cfg)
    args.output.mkdir(parents=True,exist_ok=False);runs=args.output/'runs';runs.mkdir()
    run_seed_jobs(dict(cfg,steps=0),runs,3,lambda seed:[sys.executable,'scripts/continue_frozen_reward_budget_control.py',
        '--stage',str(args.stage),'--seed',str(seed),'--output',str(runs/f'seed{seed}')])
    rows=[audit_control(runs/f'seed{seed}',args.stage/'runs'/f'seed{seed}') for seed in cfg['seeds']]
    config=read(runs/f"seed{cfg['seeds'][0]}"/'manifest.json')['config']
    require(all(read(runs/f'seed{s}'/'manifest.json')['config']==config for s in cfg['seeds']),'Mixed continuation configurations')
    result=dict(config=config,seeds=rows,supervised_only=True,mean_success_rate=statistics.mean(r['success_rate'] for r in rows),
        ppo_transitions=0,continuation_optimizer_steps=sum(r['actual_supervised_optimizer_steps'] for r in rows),
        source_sha256=digest(Path(__file__)),matched_treatment_summary_sha256=digest(args.stage/'audit/summary.json'))
    (args.output/'audit').mkdir();(args.output/'audit/summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seeds=len(rows),mean_success_rate=result['mean_success_rate'],ppo_transitions=0)))


if __name__=='__main__':main()
