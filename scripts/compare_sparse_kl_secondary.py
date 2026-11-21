"""Compare sparse+KL against the prespecified sparse no-KL secondary control."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
from compare_drawer_rewards import read_group
from rl_project.sparse_kl_train import validate_config
from rl_project.paths import ROOT


def sha(p):
    """Return the SHA256 hexadecimal digest of the file bytes at p."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    """Validate the completed sparse-plus-KL group against its predefined sparse no-KL control and save paired outcomes."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--treatment',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    stage=args.treatment;status=json.loads((stage/'status.json').read_text())
    if status['phase']!='complete' or any(x['exit_code'] for x in status['completed']):raise ValueError('Incomplete treatment')
    cfg,treatment=read_group(stage/'audit',False);validate_config(cfg)
    if cfg['engineering_smoke']:raise ValueError('Not formal evidence')
    control_stage=(ROOT/cfg['secondary_control_runs']).parent
    cc,control=read_group(control_stage/'audit',False)
    if cc!=json.loads((ROOT/cfg['secondary_control_config']).read_text()):raise ValueError('Wrong secondary control')
    paired=json.loads((stage/'paired_protocol.json').read_text())
    if paired['engineering_smoke'] or paired['secondary_algorithm_change']!={'target_kl':[None,.02]}:raise ValueError('Missing secondary audit')
    rows=[];episodes=[]
    for seed in cfg['seeds']:
        a,b=control[seed],treatment[seed]
        if b['ppo']!=dict(a['ppo'],target_kl=.02) or sorted(a['final'])!=sorted(b['final']):raise ValueError('Non-KL difference')
        for label,root,items in [('control',control_stage,paired['secondary_controls']),('treatment',stage,paired['treatment'])]:
            run=root/'runs'/f'seed{seed}';audit=next(x for x in items if x['seed']==seed)
            for name,key in [('final_model.zip','model_sha256'),('final_vecnormalize.pkl','normalization_sha256')]:
                if sha(run/name)!=audit[key]:raise ValueError('Model differs from actual checkpoint audit')
            if label=='control' and sha(run/'manifest.json')!=cfg['secondary_control_manifest_sha256'][str(seed)]:raise ValueError('Not frozen secondary source')
        av,bv=statistics.mean(a['final'].values()),statistics.mean(b['final'].values())
        rows.append(dict(seed=seed,control_final_success_rate=av,treatment_final_success_rate=bv,difference_pp=100*(bv-av)))
        episodes.extend(dict(seed=seed,initial_state_id=i,control=a['final'][i],treatment=b['final'][i]) for i in sorted(a['final']))
    report=dict(seeds=rows,mean_difference_pp=statistics.mean(r['difference_pp'] for r in rows),
                sample_sd_difference_pp=statistics.stdev(r['difference_pp'] for r in rows),
                algorithm_change={'target_kl':[None,.02]},reward='original_sparse',
                primary='All three fixed-budget final models on original validation states 30-39',
                control_summary_sha256=sha(control_stage/'audit/summary.json'),treatment_summary_sha256=sha(stage/'audit/summary.json'))
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    with (args.output/'paired.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(episodes[0]));writer.writeheader();writer.writerows(episodes)
    print(json.dumps(report))


if __name__=='__main__':main()
