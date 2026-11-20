"""Archive doubled-budget auxiliary PPO, exact prefix and both matched BC comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time
import zipfile
import torch
from archive_bc_results import sha,read,require,completed,validation,check_zip,check_diagnosis,write_zip
from archive_bc_lr_results import demo_inventory
from archive_aux_bc_preflight import raw_inventory,comparison_equal
from build_budget_formal_demo import panels
from compare_budget_bc import compare
from compare_bc_lr_drift import compare as compare_drift
from summarize_ladder import audit as audit_stage
from rl_project.budget_train import validate_config
from rl_project.budget_audit import audit_prefix,rows as prefix_rows,compare_rows
from rl_project.paths import ROOT


def validate_formal(base):
    stage=base/'formal';control=base/'continued_bc';campaign=read(base/'campaign_status.json')
    completed(campaign,12);completed(read(stage/'status.json'),10)
    cfg=read(ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json');validate_config(cfg)
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703] and cfg['steps']==2007040
        and campaign['active_pid'] is None and campaign['config_sha256']==sha(ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json')
        and campaign['engineering_archive_sha256']==sha(ROOT/'doc/results/aux_bc_budget/libero_preflight/archive_sha256.json')
        and campaign['runner_sha256']==sha(ROOT/'scripts/run_budget_campaign.py')
        and campaign['auxiliary_coefficient']==.1 and campaign['new_initialization_updates']==0
        and campaign['matched_bc_continuation_required'], 'Campaign protocol or gates differ')
    for name,digest in campaign['dependencies_sha256'].items():
        require(sha(ROOT/name)==digest and hashlib.sha256(subprocess.check_output(['git','show',campaign['project_commit']+':'+name])).hexdigest()==digest,
            'Campaign source differs from frozen Git version: '+name)
    summary=read(stage/'audit/summary.json');actual,_,_=audit_stage(stage/'runs',ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json')
    require(summary==actual and cfg==summary['config'] and campaign['summary_sha256']==sha(stage/'audit/summary.json')
        and campaign['stable_pass']==summary['stable_pass'] and campaign['observed_feasible']==summary['observed_feasible'],
        'Actual model/evaluation audit differs')
    paired=read(stage/'paired_protocol.json');require(paired['algorithm_change']=={'ppo_transitions_per_seed':[1003520,2007040]}
        and not paired['engineering_smoke'],'Wrong formal intervention')
    comparison=compare(stage,control)
    require(comparison_equal(comparison,read(stage/'comparison/summary.json'))
        and campaign['comparison_sha256']==sha(stage/'comparison/summary.json')
        and campaign['continued_bc_summary_sha256']==sha(control/'audit/summary.json'),'Four-condition comparison changed')
    primary={k:{} for k in ('bc','ppo','continued')};models={k:{} for k in primary}
    for row in summary['seeds']:
        seed=row['seed'];run=stage/'runs'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(not manifest['project_dirty'] and manifest['project_commit']==campaign['project_commit']
            and manifest['config']==cfg and row['parameter_count']==997711, 'Unfrozen training provenance')
        old=next(x for x in paired['treatment'] if x['seed']==seed)
        require(old['auxiliary_bc']==row['auxiliary_bc'] and old['bc_reuse']==row['bc_reuse']
            and old['bc_initialization']==row['bc_initialization'] and old['budget_prefix']==row['budget_prefix'],'Paired accounting differs')
        pure_manifest=read(control/'runs'/f'seed{seed}'/'manifest.json')
        require(not pure_manifest['project_dirty'] and pure_manifest['source_sha256']==cfg['auxiliary_bc']['matched_bc_continuation']['source_sha256'],
            'Unfrozen pure BC continuation source')
        for kind,root,prefix,filename,steps in [('bc',stage,'bc','bc_validation.csv',0),('ppo',stage,'final','validation.csv',cfg['steps']),('continued',control,'final','validation.csv',0)]:
            folder=root/'runs'/f'seed{seed}';primary[kind][seed]=validation(folder/filename,steps,cfg['eval_state_ids'])
            models[kind][str(seed)]=sha(folder/f'{prefix}_model.zip')
    diagnostics={};traces={}
    for kind,root,condition_cfg in [('ppo',stage,cfg),('continued',control,read(control/'audit/summary.json')['config'])]:
        for mode in ('deterministic','sampled'):
            folder=root/f'diagnosis_{mode}';key=f'{kind}_{mode}'
            diagnostics[key]=check_diagnosis(folder,condition_cfg,'ppo',mode,models[kind],primary[kind])
            for p in folder.glob('*_trajectory.json'):traces[f'{key}/{p.name}']=p
    historical=ROOT/'outputs/bc_initialization/formal';old_cfg=read(historical/'audit/summary.json')['config']
    for mode in ('deterministic','sampled'):
        folder=historical/f'bc_{mode}';key=f'bc_{mode}_historical_reference'
        diagnostics[key]=check_diagnosis(folder,old_cfg,'bc',mode,models['bc'],primary['bc'])
        for p in folder.glob('*_trajectory.json'):traces[f'{key}/{p.name}']=p
    require(len(traces)==180,'Missing native diagnostic coverage')
    prefix_proof=read(base/'prefix_checks/verification.json')
    require(prefix_proof['passed'] and not prefix_proof['engineering_only']
        and prefix_proof['stage_summary_sha256']==sha(stage/'audit/summary.json')
        and campaign['prefix_verification_sha256']==sha(base/'prefix_checks/verification.json')
        and prefix_proof['source_sha256']==sha(ROOT/'scripts/verify_budget_prefix.py')
        and prefix_proof['ppo_transitions_added']==prefix_proof['gradient_updates_added']==0
        and [r['seed'] for r in prefix_proof['seeds']]==cfg['seeds'], 'Wrong formal prefix validation source')
    for seed in cfg['seeds']:
        actual_prefix=audit_prefix(stage/'runs'/f'seed{seed}',cfg,seed)
        proof=next(r for r in prefix_proof['seeds'] if r['seed']==seed)
        require(all(proof[k]==v for k,v in actual_prefix.items()) and proof['independent_final_evaluation_rows_matched']==10,
                'Formal prefix audit differs')
        csv_path=base/'prefix_checks'/f'seed{seed}_validation.csv'
        require(sha(csv_path)==proof['validation_sha256'],'Changed formal prefix validation CSV')
        ref=prefix_rows(ROOT/cfg['budget_extension']['prefix_runs']/f'seed{seed}'/'validation.csv')
        last=max(int(r['evaluation']) for r in ref)
        compare_rows([r for r in ref if int(r['evaluation'])==last],prefix_rows(csv_path),
            ('episode','return','success','goal_gap','initial_state_id'))
    check_zip(stage/'audit/evidence.zip')
    torch.set_num_threads(1);drift=compare_drift(ROOT/'outputs/aux_bc/formal_drift',base/'formal_drift')
    drift_summary=read(base/'formal_drift/summary.json')
    require(not drift['engineering_only'] and drift_summary['stage_summary_sha256']==sha(stage/'audit/summary.json'), 'Wrong final drift source')
    for row in drift_summary['seeds']:
        actual=next(x for x in summary['seeds'] if x['seed']==row['seed']);run=stage/'runs'/f"seed{row['seed']}"
        require(all(sha(run/name)==digest for name,digest in row['source_sha256'].items())
            and row['ppo_primary_success_rate']==actual['success_rate']
            and row['bc_primary_success_rate']==actual['bc_initialization']['bc_success_rate'],'Offline drift uses different models or scores')
    return summary,comparison,primary,diagnostics,traces,drift


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--base',type=Path,default=ROOT/'outputs/aux_bc_budget')
    parser.add_argument('--output',type=Path,default=ROOT/'doc/results/aux_bc_budget/final');args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    base=args.base.resolve();stage=base/'formal';control=base/'continued_bc'
    summary,comparison,primary,diagnostics,traces,drift=validate_formal(base);cfg=summary['config'];run=stage/'runs/seed701';pure=control/'runs/seed701'
    specs={stage/'replay':('final',cfg['steps'],'deterministic',run/'final_model.zip','ppo')}
    for mode in ('deterministic','sampled'):
        for step in cfg['retained_steps']:
            specs[stage/'rollouts'/f'step{step}_{mode}']=('latest',step,mode,run/'checkpoints'/f'step{step}'/'latest_model.zip','intermediate')
        specs[control/('replay' if mode=='deterministic' else 'replay_sampled')]=('final',0,mode,pure/'final_model.zip','continued')
    videos=raw_inventory(specs,cfg,primary)
    expected={name+'_state30':[p for _,p in clips] for name,_,clips in panels(stage,control,cfg)}
    demos,references=demo_inventory(stage,cfg,expected)
    roots=(stage,control,base/'formal_drift',base/'prefix_checks')
    references=[r for r in references if not any(Path(r['path']).is_relative_to(p) for p in roots)]
    old_videos={str(Path(r['path']).resolve()):r for folder in ('bc_initialization','aux_bc')
        for r in read(ROOT/f'doc/results/{folder}/final/video_inventory.json')}
    for ref in references:require(ref['path'] in old_videos and old_videos[ref['path']]['sha256']==ref['sha256'],'Historical video reference changed')
    actual={str(p.resolve()) for root in roots for p in root.rglob('*.mp4')}
    require(len(videos)==27 and len(demos)==8 and len(references)==3
        and actual=={str(Path(r['path']).resolve()) for r in videos+demos},'Formal raw/demo inventory differs')
    require({p.parent for root in roots for p in root.rglob('replay.json')}==set(specs),'Unexpected formal replay group')
    files={str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=sha(p)) for root in roots for p in sorted(root.rglob('*')) if p.is_file()}
    files['campaign_status.json']=dict(bytes=(base/'campaign_status.json').stat().st_size,sha256=sha(base/'campaign_status.json'))
    staging=args.output.with_name(f'.formal-staging-{time.time_ns()}');staging.mkdir(parents=True,exist_ok=False)
    for origin,name in [(stage/'audit','audit'),(stage/'comparison','comparison'),(control/'audit','continued_bc/audit')]:shutil.copytree(origin,staging/name)
    for origin,name in [(base/'campaign_status.json','campaign_status.json'),(stage/'status.json','stage_status.json'),
        (stage/'paired_protocol.json','paired_protocol.json'),(control/'runs/status.json','continued_bc/status.json'),
        (base/'formal_drift/summary.json','drift_summary.json')]:shutil.copy2(origin,staging/name)
    shutil.copytree(base/'prefix_checks',staging/'prefix_checks')
    (staging/'drift_comparison.json').write_text(json.dumps(drift,indent=2)+'\n')
    for seed in cfg['seeds']:
        for root,label,names in [(stage,'ppo',('manifest.json','complete.json','optimizer_steps.json','validation.csv','progress.csv',
            'bc_validation.csv','bc_initialization.json','bc_metrics.jsonl','initialization_reuse.json','bc_revalidation.csv','auxiliary_accounting.json','auxiliary_batches.jsonl')),
            (control,'continued_bc',('manifest.json','complete.json','validation.csv','continuation_accounting.json','auxiliary_batches.jsonl'))]:
            target=staging/label/f'seed{seed}';target.mkdir(parents=True)
            for name in names:shutil.copy2(root/'runs'/f'seed{seed}'/name,target/name)
    write_zip(staging/'diagnostic_trajectories.zip',traces)
    for name,data in diagnostics.items():(staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    write_zip(staging/'replay_evidence.zip',{str(p.relative_to(base)):p for root in roots for p in root.rglob('*.json')
        if any(x in ('replay','replay_sampled','rollouts','demo') for x in p.relative_to(root).parts)})
    for name,data in [('video_inventory',videos),('demo_index',demos),('reused_video_references',references)]:
        (staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as z:z.writestr('manifest.json',json.dumps(files,indent=2))
    for name,row in files.items():require((base/name).stat().st_size==row['bytes'] and sha(base/name)==row['sha256'],'Source changed during archive')
    steps=sum(r['joint_optimizer_steps'] for r in comparison['costs'])
    result=dict(verified_sha256=True,files=len(files),bytes=sum(r['bytes'] for r in files.values()),
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        research_training_runs=3,steps_per_seed=2007040,ppo_transitions=6021120,
        repeated_prefix_transitions=3010560,extension_transitions=3010560,
        new_supervised_initialization_phases=0,new_initialization_updates=0,shared_historical_initialization_phases=3,
        shared_historical_initialization_updates=30000,shared_demonstration_transitions=6369,
        joint_optimizer_steps=steps,auxiliary_bc_minibatches=steps,auxiliary_sample_exposures=steps*256,
        matched_pure_bc_phases=3,matched_pure_bc_optimizer_steps=sum(r['matched_pure_bc_optimizer_steps'] for r in comparison['costs']),
        independent_prefix_validation_actions=read(base/'prefix_checks/verification.json')['independent_validation_actions'],
        matched_pure_bc_ppo_transitions=0,raw_videos=27,demos=8,reused_raw_videos=3,
        finalizer_sha256=sha(Path(__file__)),verified_at=time.time())
    (staging/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},indent=2)+'\n')
    staging.rename(args.output);print(json.dumps(dict(output=str(args.output),**result)))


if __name__=='__main__':main()
