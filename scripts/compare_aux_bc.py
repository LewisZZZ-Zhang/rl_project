"""Compare shared BC, method15 PPO, method16 PPO+BC and matched BC continuation."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require,compare_initialization_csv
from rl_project.aux_bc_train import validate_config
from rl_project.aux_bc_audit import audit_auxiliary
from rl_project.bc_lr_audit import audit_reuse
from run_aux_bc_controls import audit_control


def final_rows(path,expected_steps):
    """Select the last evaluation and require all ten native validation states at the expected fixed checkpoint."""
    all_rows=list(csv.DictReader(path.open()));last=max(int(r['evaluation']) for r in all_rows)
    rows=[r for r in all_rows if int(r['evaluation'])==last]
    require([int(r['initial_state_id']) for r in rows]==list(range(30,40))
        and all(int(r['step'])==expected_steps and float(r['success']) in (0.,1.)
            and float(r['return'])==float(r['success']) for r in rows),'Incomplete native final evaluation')
    return rows


def compare(stage,continued):
    """Validate shared initialization and actual supervision matching, then compare all four final-policy conditions."""
    summary=read(stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    parent=ROOT/'outputs/bc_learning_rate'/('libero_preflight' if cfg['engineering_smoke'] else 'formal')
    parent_summary=read(parent/'audit/summary.json');pcfg=parent_summary['config']
    require(pcfg['seeds']==cfg['seeds'] and pcfg['steps']==cfg['steps']
        and read(stage/'status.json')['phase']=='complete','Unmatched PPO treatment/control')
    conditions={k:[] for k in ('bc_only','ppo_only','ppo_plus_bc','matched_bc_continuation')}
    pairs=[];costs=[];sources={}
    for seed in cfg['seeds']:
        treatment=stage/'runs'/f'seed{seed}';control=parent/'runs'/f'seed{seed}';pure=continued/'runs'/f'seed{seed}'
        aux=audit_auxiliary(treatment,cfg,seed);old=audit_reuse(control,pcfg,seed);bc=audit_control(pure,treatment)
        require(digest(treatment/'bc_model.zip')==digest(control/'bc_model.zip')==digest(pure/'bc_model.zip')
            and digest(treatment/'bc_vecnormalize.pkl')==digest(control/'bc_vecnormalize.pkl')==digest(pure/'bc_vecnormalize.pkl'),
            'Four conditions did not share the same initializer')
        compare_initialization_csv(treatment/'bc_validation.csv',control/'bc_validation.csv')
        files={'bc_only':(treatment/'bc_validation.csv',0),
            'ppo_only':(control/'validation.csv',cfg['steps']),
            'ppo_plus_bc':(treatment/'validation.csv',cfg['steps']),
            'matched_bc_continuation':(pure/'validation.csv',0)}
        rows={k:final_rows(path,steps) for k,(path,steps) in files.items()}
        for kind,values in rows.items():
            rate=statistics.mean(float(r['success']) for r in values)
            conditions[kind].append(dict(seed=seed,success_rate=rate,successes=int(rate*10),episodes=10))
        for i,state in enumerate(range(30,40)):
            pairs.append(dict(seed=seed,initial_state_id=state,**{k:int(float(v[i]['success'])) for k,v in rows.items()}))
        costs.append(dict(seed=seed,inherited_initialization_updates=10000,new_initialization_updates=0,
            ppo_only_steps=cfg['steps'],ppo_only_optimizer_steps=old['optimizer_steps'],
            ppo_plus_bc_steps=cfg['steps'],joint_optimizer_steps=aux['joint_optimizer_steps'],
            auxiliary_bc_minibatches=aux['auxiliary_minibatches'],auxiliary_sample_exposures=aux['sample_exposures'],
            matched_pure_bc_optimizer_steps=bc['actual_supervised_optimizer_steps'],matched_pure_bc_ppo_steps=0,
            matched_indices_sha256=aux['indices_sha256']))
        for path,_ in files.values():sources[str(path)]=digest(path)
        for run in (treatment,control,pure):
            for name in ('manifest.json','final_model.zip','final_vecnormalize.pkl'):sources[str(run/name)]=digest(run/name)
    statistics_by_condition={k:dict(mean_success_rate=statistics.mean(r['success_rate'] for r in v),seeds=v) for k,v in conditions.items()}
    differences={}
    for a,b in [('ppo_plus_bc','ppo_only'),('ppo_plus_bc','bc_only'),('ppo_plus_bc','matched_bc_continuation'),('matched_bc_continuation','bc_only')]:
        per_seed=[dict(seed=x['seed'],difference_pp=100*(x['success_rate']-y['success_rate']))
            for x,y in zip(conditions[a],conditions[b])]
        differences[a+'_minus_'+b]=dict(mean_difference_pp=statistics.mean(x['difference_pp'] for x in per_seed),seeds=per_seed)
    return dict(verified=True,engineering_only=cfg['engineering_smoke'],config=cfg,conditions=statistics_by_condition,
        differences=differences,paired_original_validation_states=pairs,costs=costs,sources_sha256=sources,
        source_sha256=digest(Path(__file__)),selection='fixed final PPO budget or matched final supervised batch; all planned seeds',
        limitations=['Same validation states are reused for iterative development; no new test claim.',
            'Matched continuation holds BC exposures fixed but freezes original RMS; comparison is the whole online pipeline, not PPO loss alone.',
            'The NLL updates actor/shared features and log standard deviation; effects cannot be attributed only to mean retention.'])


def main():
    """Save the complete auxiliary-BC comparison, per-state paired outcomes, and separate learning-cost accounting."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--continued',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=compare(args.stage,args.continued);args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'paired_validation.csv').open('x',newline='') as f:
        rows=result['paired_original_validation_states'];w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v['mean_success_rate'] for k,v in result['conditions'].items()}))


if __name__=='__main__':main()
