"""Compare a shared BC initialization with two controlled PPO learning rates."""
import argparse
import csv
import json
import statistics
from pathlib import Path
from compare_bc_initialization import validation
from rl_project.bc_lr_train import validate_config,digest,read,require
from rl_project.bc_lr_audit import audit_reuse
from rl_project.paths import ROOT


def compare(stage,engineering=False):
    """Validate exact BC reuse and fixed-final paired learning-rate outcomes, returning aggregate and per-state comparisons."""
    summary=read(stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    require(cfg['engineering_smoke']==engineering and read(stage/'status.json')['phase']=='complete','Wrong phase or incomplete group')
    control=(ROOT/cfg['bc_reuse']['source_runs']).parent
    old_summary=read(control/'audit/summary.json')
    require(digest(control/'audit/summary.json')==cfg['bc_reuse']['source_summary_sha256'],'Changed control summary')
    paired=read(stage/'paired_protocol.json');rows=[];episodes=[]
    primary=None if engineering else read(stage/'comparison/comparison.json')
    for seed in cfg['seeds']:
        run=stage/'runs'/f'seed{seed}';old=control/'runs'/f'seed{seed}'
        row=next(r for r in summary['seeds'] if r['seed']==seed)
        old_row=next(r for r in old_summary['seeds'] if r['seed']==seed)
        audited=next(r for r in paired['treatment'] if r['seed']==seed)
        reuse=audit_reuse(run,cfg,seed)
        require(reuse==row['bc_reuse']==audited['bc_reuse'],'Reuse audit changed')
        require(digest(run/'final_model.zip')==row['checkpoint_sha256']['final_model.zip']
                and digest(old/'final_model.zip')==old_row['checkpoint_sha256']['final_model.zip'],'Final checkpoint changed')
        bc=validation(run/'bc_validation.csv',0)
        high=validation(old/'validation.csv',cfg['steps']);low=validation(run/'validation.csv',cfg['steps'])
        b,h,l=(statistics.mean(v.values()) for v in (bc,high,low))
        require(b==row['bc_initialization']['bc_success_rate']==old_row['bc_initialization']['bc_success_rate']
                and h==old_row['success_rate'] and l==row['success_rate'],'Scores differ from actual audited checkpoints')
        if primary is not None:
            pair=next(r for r in primary['seeds'] if r['seed']==seed)
            require(h==pair['control']['final_success_rate'] and l==pair['treatment']['final_success_rate'],'Primary comparison differs')
        rows.append(dict(seed=seed,bc_only=b,bc_ppo_lr_3e4=h,bc_ppo_lr_3e5=l,
            lower_lr_vs_original_lr_difference_pp=100*(l-h),lower_lr_vs_bc_difference_pp=100*(l-b),
            original_lr_vs_bc_difference_pp=100*(h-b),new_supervised_updates=0,
            inherited_supervised_updates=10000,ppo_transitions_per_rate=cfg['steps'],
            initial_policy_tensor_sha256=reuse['initial_policy_tensor_sha256'],
            shared_bc_model_sha256=reuse['source_bc_model_sha256'],shared_bc_norm_sha256=reuse['source_bc_normalization_sha256']))
        episodes.extend(dict(seed=seed,initial_state_id=i,bc_only=bc[i],bc_ppo_lr_3e4=high[i],bc_ppo_lr_3e5=low[i]) for i in sorted(bc))
    result=dict(seeds=rows,engineering_only=engineering,new_supervised_updates=0,
        mean_bc_only_success_rate=statistics.mean(r['bc_only'] for r in rows),
        mean_original_lr_success_rate=statistics.mean(r['bc_ppo_lr_3e4'] for r in rows),
        mean_lower_lr_success_rate=statistics.mean(r['bc_ppo_lr_3e5'] for r in rows),
        mean_lower_lr_vs_original_lr_difference_pp=statistics.mean(r['lower_lr_vs_original_lr_difference_pp'] for r in rows),
        mean_lower_lr_vs_bc_difference_pp=statistics.mean(r['lower_lr_vs_bc_difference_pp'] for r in rows),
        treatment_summary_sha256=digest(stage/'audit/summary.json'),control_summary_sha256=digest(control/'audit/summary.json'),
        source_sha256=digest(Path(__file__)),dataset_summary_sha256=cfg['bc_initialization']['dataset_summary_sha256'],
        shared_demonstration_transitions=6369,shared_historical_supervised_updates=30000,
        shared_historical_teacher_collection_physical_steps=cfg['bc_initialization']['teacher_collection_physical_steps'],
        note='All three conditions share the identical saved BC initializer per seed. Method 15 adds three PPO runs and zero BC fits. '
             'Demonstrations and supervised updates are historical shared costs, not free data or new training. '
             'Fixed-budget final original-state validation, reused exploratory validation states; no test generalization claim. '
             'Changing learning rate can change KL early stopping, optimizer update counts and elapsed time.')
    return result,episodes


def main():
    """Write the formal shared-BC learning-rate comparison and all paired validation-state outcomes."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result,episodes=compare(args.stage)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'paired.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(episodes[0]));writer.writeheader();writer.writerows(episodes)
    print(json.dumps(result))


if __name__=='__main__':main()
