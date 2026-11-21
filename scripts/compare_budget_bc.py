"""Compare final short/long PPO+BC budgets and both matched pure-BC controls."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require,compare_initialization_csv
from rl_project.budget_train import validate_config
from rl_project.aux_bc_audit import audit_auxiliary
from rl_project.budget_audit import audit_prefix
from run_aux_bc_controls import audit_control
from compare_aux_bc import final_rows


def compare(stage,continued):
    """Validate short/long shared-BC runs and their actual matched-supervision controls, then return all five final conditions."""
    stage=stage.resolve();continued=continued.resolve()
    summary=read(stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    parent=(ROOT/cfg['budget_extension']['prefix_runs']).parent
    pure_parent=ROOT/('outputs/aux_bc/libero_preflight_v1/continued_bc' if cfg['engineering_smoke'] else 'outputs/aux_bc/continued_bc')
    pcfg=read(parent/'audit/summary.json')['config']
    require(pcfg['seeds']==cfg['seeds'] and pcfg['steps']*2==cfg['steps']
        and read(stage/'status.json')['phase']=='complete','Unmatched budget treatment/control')
    conditions={k:[] for k in ('bc_only','short_ppo_bc','long_ppo_bc','short_matched_bc','long_matched_bc')}
    pairs=[];costs=[];sources={};prefixes=[]
    for seed in cfg['seeds']:
        treatment=stage/'runs'/f'seed{seed}';control=parent/'runs'/f'seed{seed}'
        pure=continued/'runs'/f'seed{seed}';old_pure=pure_parent/'runs'/f'seed{seed}'
        aux=audit_auxiliary(treatment,cfg,seed);old=audit_auxiliary(control,pcfg,seed)
        bc=audit_control(pure,treatment);old_bc=audit_control(old_pure,control)
        prefixes.append(audit_prefix(treatment,cfg,seed))
        for name in ('bc_model.zip','bc_vecnormalize.pkl'):
            require(len({digest(r/name) for r in (treatment,control,pure,old_pure)})==1,'Five conditions have different initializers')
        compare_initialization_csv(treatment/'bc_validation.csv',control/'bc_validation.csv')
        files={'bc_only':(treatment/'bc_validation.csv',0),'short_ppo_bc':(control/'validation.csv',pcfg['steps']),
            'long_ppo_bc':(treatment/'validation.csv',cfg['steps']),'short_matched_bc':(old_pure/'validation.csv',0),
            'long_matched_bc':(pure/'validation.csv',0)}
        rows={k:final_rows(path,steps) for k,(path,steps) in files.items()}
        for kind,values in rows.items():
            wins=sum(int(float(r['success'])) for r in values)
            conditions[kind].append(dict(seed=seed,success_rate=wins/10,successes=wins,episodes=10))
        for i,state in enumerate(range(30,40)):
            pairs.append(dict(seed=seed,initial_state_id=state,**{k:int(float(v[i]['success'])) for k,v in rows.items()}))
        costs.append(dict(seed=seed,inherited_initialization_updates=10000,new_initialization_updates=0,
            short_ppo_steps=pcfg['steps'],long_ppo_steps=cfg['steps'],new_ppo_transitions=cfg['steps'],
            repeated_prefix_transitions=pcfg['steps'],extension_transitions=cfg['steps']-pcfg['steps'],
            short_joint_optimizer_steps=old['joint_optimizer_steps'],short_auxiliary_exposures=old['sample_exposures'],
            joint_optimizer_steps=aux['joint_optimizer_steps'],auxiliary_bc_minibatches=aux['auxiliary_minibatches'],
            auxiliary_sample_exposures=aux['sample_exposures'],
            short_pure_bc_optimizer_steps=old_bc['actual_supervised_optimizer_steps'],
            matched_pure_bc_optimizer_steps=bc['actual_supervised_optimizer_steps'],matched_pure_bc_ppo_steps=0,
            matched_indices_sha256=aux['indices_sha256']))
        for path,_ in files.values():sources[str(path)]=digest(path)
        for run in (treatment,control,pure,old_pure):
            for name in ('manifest.json','final_model.zip','final_vecnormalize.pkl'):sources[str(run/name)]=digest(run/name)
    groups={k:dict(mean_success_rate=statistics.mean(r['success_rate'] for r in v),seeds=v) for k,v in conditions.items()}
    differences={}
    for a,b in [('long_ppo_bc','short_ppo_bc'),('long_ppo_bc','bc_only'),('long_ppo_bc','long_matched_bc'),
                ('short_ppo_bc','short_matched_bc'),('long_matched_bc','short_matched_bc')]:
        per_seed=[dict(seed=x['seed'],difference_pp=100*(x['success_rate']-y['success_rate'])) for x,y in zip(conditions[a],conditions[b])]
        differences[a+'_minus_'+b]=dict(mean_difference_pp=statistics.mean(x['difference_pp'] for x in per_seed),seeds=per_seed)
    return dict(verified=True,engineering_only=cfg['engineering_smoke'],config=cfg,conditions=groups,differences=differences,
        paired_original_validation_states=pairs,costs=costs,prefixes=prefixes,sources_sha256=sources,source_sha256=digest(Path(__file__)),
        selection='all fixed-budget final PPO models and full-exposure-matched final BC controls',
        limitations=['Exploratory reuse of validation states; no new held-out test claim.',
            'Long budget is additional compute, not an architecture improvement; the complete repeated prefix counts.',
            'Each pure BC control freezes initial normalization; online versus supervised comparisons do not isolate PPO loss.'])


def main():
    """Save the completed budget comparison, full repeated-prefix costs, and paired original-state outcomes."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--continued',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=compare(args.stage,args.continued);args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'paired_validation.csv').open('x',newline='') as f:
        rows=result['paired_original_validation_states'];w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v['mean_success_rate'] for k,v in result['conditions'].items()}))


if __name__=='__main__':main()
