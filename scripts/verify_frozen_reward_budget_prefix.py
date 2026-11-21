"""Independently replay post-update prefix checkpoints, outside all learner processes."""
import argparse
import csv
from pathlib import Path
import json
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv
from rl_project.bc_lr_train import read,digest,require
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.frozen_reward_budget_audit import audit_prefix,rows,compare_rows
from continue_frozen_reward_control import evaluate


def main():
    """Replay every original-budget boundary through the same native224 visual path."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    summary=read(args.stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    require(read(args.stage/'status.json')['phase']=='complete','Wait for all training and standard stage output')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);results=[];actions=0
    for seed in cfg['seeds']:
        run=args.stage/'runs'/f'seed{seed}';prefix=run/'post_update_prefix'
        result=audit_prefix(run,cfg,seed)
        model=PPO.load(prefix/'latest_model.zip',device='cuda')
        norm=VecNormalize.load(prefix/'latest_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False
        try:physical=evaluate(model,norm,cfg,args.output/f'seed{seed}_validation.csv')
        finally:norm.close()
        reference=ROOT/cfg['budget_extension']['prefix_runs']/f'seed{seed}'
        expected=rows(reference/'validation.csv');last=max(int(r['evaluation']) for r in expected)
        expected=[r for r in expected if int(r['evaluation'])==last]
        actual=rows(args.output/f'seed{seed}_validation.csv')
        matched=compare_rows(expected,actual,('episode','return','success','goal_gap','initial_state_id'))
        result.update(independent_final_evaluation_rows_matched=matched,validation_environment_actions=physical,
            final_prefix_successes=sum(int(float(r['success'])) for r in actual),
            validation_sha256=digest(args.output/f'seed{seed}_validation.csv'))
        results.append(result);actions+=physical
    proof=dict(passed=True,engineering_only=cfg['engineering_smoke'],seeds=results,ppo_transitions_added=0,
        gradient_updates_added=0,independent_validation_actions=actions,
        stage_summary_sha256=digest(args.stage/'audit/summary.json'),source_sha256=digest(Path(__file__)),
        note='Independent post-training replays; CSV step=0 denotes no training within this diagnostic. Actual checkpoint steps are prefix_steps.')
    (args.output/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True,prefix_steps=cfg['budget_extension']['prefix_steps'],matched_episodes=sum(r['independent_final_evaluation_rows_matched'] for r in results))))


if __name__=='__main__':main()
