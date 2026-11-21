"""Report paired BC-only, BC+PPO and from-scratch scores without merging costs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from rl_project.paths import ROOT
from rl_project.bc_train import validate_config


def sha(p):
    """Return the SHA256 hexadecimal digest of the file bytes at p."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validation(path,step):
    """Return last-evaluation success by initial state after checking all ten states and the required step."""
    rows=list(csv.DictReader(path.open()));last=max(int(r['evaluation']) for r in rows)
    rows=[r for r in rows if int(r['evaluation'])==last]
    if len(rows)!=10 or {int(r['initial_state_id']) for r in rows}!=set(range(30,40)) or any(int(r['step'])!=step for r in rows):
        raise ValueError('Incomplete fixed-checkpoint validation')
    return {int(r['initial_state_id']):float(r['success']) for r in rows}


def main():
    """Compare complete formal BC-only, BC-then-PPO, and from-scratch outcomes while keeping added supervision costs explicit."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    summary=json.loads((args.stage/'audit/summary.json').read_text());cfg=summary['config'];validate_config(cfg)
    stage_status=json.loads((args.stage/'status.json').read_text())
    if cfg['engineering_smoke'] or stage_status['phase']!='complete':raise ValueError('Require complete formal group')
    paired=json.loads((args.stage/'paired_protocol.json').read_text());primary=json.loads((args.stage/'comparison/comparison.json').read_text())
    control=(ROOT/cfg['control_runs']).parent;rows=[];episodes=[]
    for seed in cfg['seeds']:
        run=args.stage/'runs'/f'seed{seed}';old=control/'runs'/f'seed{seed}'
        row=next(r for r in summary['seeds'] if r['seed']==seed);audit=next(r for r in paired['treatment'] if r['seed']==seed)
        init=row['bc_initialization']
        if (not init['verified'] or audit['bc_initialization']!=init
                or sha(run/'bc_model.zip')!=init['bc_model_sha256'] or sha(run/'bc_vecnormalize.pkl')!=init['bc_normalization_sha256']
                or sha(run/'final_model.zip')!=row['checkpoint_sha256']['final_model.zip']
                or sha(old/'manifest.json')!=cfg['control_manifest_sha256'][str(seed)]):raise ValueError('BC or final model provenance differs')
        bc=validation(run/'bc_validation.csv',0);final=validation(run/'validation.csv',cfg['steps']);scratch=validation(old/'validation.csv',cfg['steps'])
        a,b,c=(statistics.mean(v.values()) for v in (scratch,bc,final))
        control_score=next(r['control']['final_success_rate'] for r in primary['seeds'] if r['seed']==seed)
        if a!=control_score or b!=init['bc_success_rate'] or c!=row['success_rate']:raise ValueError('Scores differ from actual checkpoint audit')
        rows.append(dict(seed=seed,from_scratch_ppo=a,bc_only=b,bc_then_ppo=c,
            ppo_after_bc_difference_pp=100*(c-b),initialized_vs_scratch_difference_pp=100*(c-a),
            supervised_gradient_steps=init['supervised_gradient_steps'],bc_seconds=init['bc_seconds'],ppo_transitions=cfg['steps']))
        episodes.extend(dict(seed=seed,initial_state_id=i,from_scratch_ppo=scratch[i],bc_only=bc[i],bc_then_ppo=final[i]) for i in sorted(bc))
    result=dict(seeds=rows,mean_ppo_after_bc_difference_pp=statistics.mean(r['ppo_after_bc_difference_pp'] for r in rows),
        mean_initialized_vs_scratch_difference_pp=statistics.mean(r['initialized_vs_scratch_difference_pp'] for r in rows),
        mean_bc_only_success_rate=statistics.mean(r['bc_only'] for r in rows),
        mean_bc_then_ppo_success_rate=statistics.mean(r['bc_then_ppo'] for r in rows),
        dataset_summary_sha256=cfg['bc_initialization']['dataset_summary_sha256'],shared_demonstration_transitions=6369,
        teacher_collection_physical_steps=cfg['bc_initialization']['teacher_collection_physical_steps'],
        treatment_summary_sha256=sha(args.stage/'audit/summary.json'),control_summary_sha256=sha(control/'audit/summary.json'),
        note='BC-only and BC+PPO are paired snapshots of the same supervised initialization, not six independent BC fits. '
             'Three PPO research runs plus three supervised initialization phases; supervised updates and teacher work are extra costs. '
             'Validation reuse is exploratory; no test-state generalization claim.')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'paired.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(episodes[0]));writer.writeheader();writer.writerows(episodes)
    print(json.dumps(result))


if __name__=='__main__':main()
