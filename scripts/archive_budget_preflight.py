"""Independently archive all auxiliary-PPO engineering and matched-BC gates."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import shutil
import socket
import statistics
import time
import zipfile
import imageio_ffmpeg
import numpy as np
from archive_bc_results import sha,read,require,completed,validation,check_zip,check_diagnosis,write_zip
from archive_bc_lr_results import demo_inventory
from compare_budget_bc import compare
from summarize_ladder import audit as audit_stage
from rl_project.budget_train import validate_config
from rl_project.budget_audit import audit_prefix
from rl_project.paths import ROOT


def comparison_equal(a,b):
    a,b=copy.deepcopy(a),copy.deepcopy(b)
    for x in (a,b):x['sources_sha256']={str(Path(k).resolve()):v for k,v in x['sources_sha256'].items()}
    return a==b


def raw_inventory(specs,cfg,primary):
    videos=[]
    for folder,(kind,step,mode,model,condition) in specs.items():
        report=read(folder/'replay.json')
        require(report['seed']==cfg['seeds'][0] and report['checkpoint_kind']==kind
            and report['checkpoint_steps']==step and report['action_mode']==mode
            and report['model_sha256']==sha(model)
            and report['training_fingerprint']==cfg['fingerprint']==report['replay_fingerprint']
            and [r['initial_state_id'] for r in report['episodes']]==[30,31,32], 'Raw replay identity differs')
        require(report['action_seed_base']==(20261119 if mode=='sampled' else None),'Unexpected replay action RNG')
        for episode in report['episodes']:
            state=episode['initial_state_id'];video=folder/f'state_{state}.mp4';trace=read(folder/f'state_{state}_trajectory.json')
            frames,_=imageio_ffmpeg.count_frames_and_secs(str(video))
            require(frames==episode['steps']+1==len(trace)+1 and 1<=len(trace)<=250
                and [r['step'] for r in trace]==list(range(1,len(trace)+1))
                and episode['return']==float(episode['final']['is_success'])
                and all(trace[-1].get(k)==v for k,v in episode['final'].items())
                and all(r['reward']==float(r['is_success']) for r in trace)
                and not any(r['is_success'] for r in trace[:-1])
                and (trace[-1]['is_success'] or len(trace)==250), 'Raw video trajectory or native result differs')
            for row in trace:
                action=np.asarray(row['action'])
                require(action.shape==(7,) and np.isfinite(action).all() and np.max(np.abs(action))<=1.000001,
                    'Invalid raw action')
            if mode=='deterministic' and condition in primary:
                original=primary[condition][cfg['seeds'][0]][state]
                require(float(original['success'])==trace[-1]['is_success']
                    and abs(float(original['goal_gap'])-trace[-1]['goal_gap'])<1e-7,'Video differs from primary evaluation')
            videos.append(dict(path=str(video),seed=cfg['seeds'][0],initial_state_id=state,frames=frames,sha256=sha(video),
                checkpoint_kind=kind,checkpoint_steps=step,action_mode=mode,condition=condition,model_sha256=sha(model)))
    return videos


def validate_engineering(campaign,finish):
    completed(read(campaign/'status.json'),7);completed(read(finish/'status.json'),6)
    stage=campaign/'stage';checks=campaign/'checks';control=campaign/'continued_bc'
    completed(read(stage/'status.json'),8);completed(read(checks/'status.json'),8)
    summary=read(stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    require(cfg['engineering_smoke'] and cfg['seeds']==[997,998,999] and cfg['steps']==4096,'Require actual three-seed engineering')
    actual,_,_=audit_stage(stage/'runs',ROOT/'configs/native-5090/auxiliary-bc-budget/smoke.json')
    require(actual==summary,'Actual engineering PPO audit differs')
    paired=read(stage/'paired_protocol.json')
    require(paired['algorithm_change']=={'ppo_transitions_per_seed':[2048,4096]} and paired['engineering_smoke'],'Unexpected auxiliary intervention')
    for row in summary['seeds']:
        other=next(r for r in paired['treatment'] if r['seed']==row['seed'])
        require(row['auxiliary_bc']==other['auxiliary_bc'] and row['bc_reuse']==other['bc_reuse'],'Stage auxiliary audit mismatch')
    comparison=compare(stage,control)
    require(comparison_equal(comparison,read(finish/'comparison/summary.json')),'Four-condition actual comparison changed')
    csv_rows=list(csv.DictReader((finish/'comparison/paired_validation.csv').open()))
    require(len(csv_rows)==30 and all(set(x)==set(y) and all(int(x[k])==y[k] for k in y)
        for x,y in zip(csv_rows,comparison['paired_original_validation_states'])),'Paired validation CSV changed')
    verify=read(checks/'verification.json');extra=read(finish/'verification.json')
    require(verify['passed'] and verify['repeated_policy_episodes']==240 and verify['exact_pairs']==120
        and verify['stage_summary_sha256']==sha(stage/'audit/summary.json')
        and verify['source_sha256']==sha(ROOT/'scripts/verify_budget_preflight.py')
        and extra['passed'] and extra['total_repeated_policy_episodes']==360 and extra['total_exact_pairs']==180
        and extra['continued_bc_repeated_episodes']==120 and extra['continued_bc_exact_pairs']==60
        and extra['source_sha256']==sha(ROOT/'scripts/finish_budget_engineering.py')
        and extra['original_verification_sha256']==sha(checks/'verification.json')
        and extra['comparison_sha256']==sha(finish/'comparison/summary.json'),'Incomplete repeat/probability gate')
    require({(r['seed'],r['checkpoint']) for r in verify['models']}=={(s,k) for s in cfg['seeds'] for k in ('bc','final')}
        and len(verify['models'])==6 and {r['seed'] for r in extra['continued_bc_models']}==set(cfg['seeds'])
        and len(extra['continued_bc_models'])==3, 'Missing nine-checkpoint coverage')
    for r in verify['models']+extra['continued_bc_models']:
        root=stage if 'checkpoint' in r else control;kind=r.get('checkpoint','final');run=root/'runs'/f"seed{r['seed']}"
        require(r['model_sha256']==sha(run/f'{kind}_model.zip') and r['normalization_sha256']==sha(run/f'{kind}_vecnormalize.pkl')
            and math.isfinite(r['frozen_logprob_approx_kl_4_to_256']) and abs(r['frozen_logprob_approx_kl_4_to_256'])<1e-4,
            'Probability gate checkpoint changed')
    primary={k:{} for k in ('bc','ppo','continued')};models={k:{} for k in primary}
    for seed in cfg['seeds']:
        for kind,root,prefix,filename,steps in [('bc',stage,'bc','bc_validation.csv',0),('ppo',stage,'final','validation.csv',4096),('continued',control,'final','validation.csv',0)]:
            run=root/'runs'/f'seed{seed}';primary[kind][seed]=validation(run/filename,steps,cfg['eval_state_ids'])
            models[kind][str(seed)]=sha(run/f'{prefix}_model.zip')
    trajectories={};diagnostics={}
    require({(g['kind'],g['mode']) for g in verify['groups']}=={(k,m) for k in ('bc','ppo') for m in ('deterministic','sampled')}
        and len(verify['groups'])==4 and {g['mode'] for g in extra['continued_bc_repeats']}=={'deterministic','sampled'},'Missing repeat condition')
    for kind in ('bc','ppo','continued'):
        for mode in ('deterministic','sampled'):
            if kind=='continued':
                folders=[control/f'diagnosis_{mode}',control/f'diagnosis_{mode}_repeat']
                group=next(g for g in extra['continued_bc_repeats'] if g['mode']==mode)
                condition_cfg=read(control/'audit/summary.json')['config']
            else:
                folders=[checks/f'{kind}_{mode}_repeat{i}' for i in (0,1)]
                group=next(g for g in verify['groups'] if g['kind']==kind and g['mode']==mode);condition_cfg=cfg
            require(len(group['trajectory_sha256'])==30 and sha(folders[0]/'summary.json')==group['summary_sha256']
                and (folders[0]/'summary.json').read_bytes()==(folders[1]/'summary.json').read_bytes(),'Repeated summary differs')
            for repeat,folder in enumerate(folders):
                data=check_diagnosis(folder,condition_cfg,'bc' if kind=='bc' else 'ppo',mode,models[kind],primary[kind])
                diagnostics[f'{kind}_{mode}_repeat{repeat}']=data
                for name,digest in group['trajectory_sha256'].items():
                    require(sha(folder/name)==digest,'Repeated diagnostic trajectory changed')
                    trajectories[f'{kind}_{mode}_repeat{repeat}/{name}']=folder/name
    require(len(trajectories)==360,'Repeated trajectory coverage mismatch')
    prefix_proof=read(campaign/'prefix_checks/verification.json')
    require(prefix_proof['passed'] and prefix_proof['engineering_only']
        and prefix_proof['stage_summary_sha256']==sha(stage/'audit/summary.json')
        and prefix_proof['source_sha256']==sha(ROOT/'scripts/verify_budget_prefix.py')
        and prefix_proof['ppo_transitions_added']==prefix_proof['gradient_updates_added']==0
        and [r['seed'] for r in prefix_proof['seeds']]==cfg['seeds'], 'Wrong prefix replay provenance')
    from rl_project.budget_audit import rows as prefix_rows,compare_rows
    for seed in cfg['seeds']:
        proof=next(r for r in prefix_proof['seeds'] if r['seed']==seed)
        actual_prefix=audit_prefix(stage/'runs'/f'seed{seed}',cfg,seed)
        require(all(proof[k]==v for k,v in actual_prefix.items()) and proof['independent_final_evaluation_rows_matched']==10,
                'Prefix proof differs from actual checkpoint')
        csv_path=campaign/'prefix_checks'/f'seed{seed}_validation.csv'
        require(sha(csv_path)==proof['validation_sha256'],'Changed independent prefix validation')
        ref=prefix_rows(ROOT/cfg['budget_extension']['prefix_runs']/f'seed{seed}'/'validation.csv')
        last=max(int(r['evaluation']) for r in ref)
        compare_rows([r for r in ref if int(r['evaluation'])==last],prefix_rows(csv_path),
            ('episode','return','success','goal_gap','initial_state_id'))
    check_zip(stage/'audit/evidence.zip')
    return summary,comparison,primary,trajectories,diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,default=Path('outputs/aux_bc_budget/libero_preflight_v2'))
    parser.add_argument('--finish',type=Path,default=Path('outputs/aux_bc_budget/libero_preflight_finish_v1'))
    parser.add_argument('--output',type=Path,default=ROOT/'doc/results/aux_bc_budget/libero_preflight');args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    summary,comparison,primary,traces,diagnostics=validate_engineering(args.campaign,args.finish)
    cfg=summary['config'];stage=args.campaign/'stage';checks=args.campaign/'checks';control=args.campaign/'continued_bc'
    run=stage/'runs/seed997';pure=control/'runs/seed997'
    specs={stage/'replay':('final',4096,'deterministic',run/'final_model.zip','ppo')}
    for mode in ('deterministic','sampled'):
        for step in cfg['retained_steps']:
            specs[stage/'rollouts'/f'step{step}_{mode}']=('latest',step,mode,run/f'checkpoints/step{step}/latest_model.zip','intermediate')
        specs[checks/f'bc_{mode}_repeat0/replay']=('bc',0,mode,run/'bc_model.zip','bc')
        specs[control/('replay' if mode=='deterministic' else 'replay_sampled')]=('final',0,mode,pure/'final_model.zip','continued')
    videos=raw_inventory(specs,cfg,primary)
    require({p.parent.resolve() for p in args.campaign.rglob('replay.json')}=={p.resolve() for p in specs},'Unexpected raw replay group')
    bc=checks/'bc_deterministic_repeat0/replay';sample=checks/'bc_sampled_repeat0/replay'
    expected={'bc_vs_bc_ppo_state30':[bc,stage/'replay'],
        'progress_state30':[bc,*[stage/'rollouts'/f'step{s}_deterministic' for s in cfg['retained_steps']],stage/'replay'],
        'exploration_bc_state30':[bc,sample],
        'exploration_step1024_state30':[stage/'rollouts/step1024_deterministic',stage/'rollouts/step1024_sampled']}
    expected.update({f'exploration_step{s}_state30':[stage/'rollouts'/f'step{s}_deterministic',stage/'rollouts'/f'step{s}_sampled'] for s in cfg['retained_steps']})
    demos,refs=demo_inventory(stage,cfg,expected)
    parent=ROOT/'outputs/aux_bc/libero_preflight_v1/stage'
    parent_pure=ROOT/'outputs/aux_bc/libero_preflight_v1/continued_bc'
    expected_extra={'four_conditions_state30':[parent/'replay',stage/'replay',parent_pure/'replay',control/'replay'],
        'matched_supervision_state30':[stage/'replay',control/'replay'],
        'continued_bc_exploration_state30':[control/'replay',control/'replay_sampled']}
    more,more_refs=demo_inventory(args.finish,cfg,expected_extra);demos+=more
    references={r['path']:r for r in refs+more_refs if not any(Path(r['path']).is_relative_to(p.resolve()) for p in (args.campaign,args.finish))}
    actual={str(p.resolve()) for root in (args.campaign,args.finish) for p in root.rglob('*.mp4')}
    require(len(videos)==27 and len(demos)==8 and actual=={str(Path(r['path']).resolve()) for r in videos+demos},'Raw/demo inventory mismatch')
    require(len(references)==2,'Expected two historical method16 state30 references')
    original_inventory=read(ROOT/'doc/results/aux_bc/libero_preflight/video_inventory.json')
    for ref in references.values():
        old=next(r for r in original_inventory if Path(r['path']).resolve()==Path(ref['path']).resolve())
        require(old['sha256']==ref['sha256'],'Historical method15 reference video changed')
    files={str(p.resolve()):dict(bytes=p.stat().st_size,sha256=sha(p))
        for root in (args.campaign,args.finish) for p in sorted(root.rglob('*')) if p.is_file()}
    staging=args.output.with_name(f'.engineering-staging-{time.time_ns()}');staging.mkdir(parents=True,exist_ok=False)
    for origin,name in [(stage/'audit','audit'),(args.finish/'comparison','comparison'),(control/'audit','continued_bc/audit')]:
        shutil.copytree(origin,staging/name)
    for origin,name in [(args.campaign/'status.json','campaign_status.json'),(stage/'status.json','stage_status.json'),
        (stage/'paired_protocol.json','paired_protocol.json'),(checks/'status.json','replay_status.json'),
        (checks/'verification.json','bc_ppo_verification.json'),(args.finish/'status.json','finish_status.json'),
        (args.finish/'verification.json','finish_verification.json'),
        (args.campaign/'prefix_checks/verification.json','prefix_verification.json')]:shutil.copy2(origin,staging/name)
    for seed in cfg['seeds']:
        for root,label,names in [(stage,'ppo',('manifest.json','complete.json','optimizer_steps.json','validation.csv','progress.csv',
            'bc_validation.csv','bc_initialization.json','bc_metrics.jsonl','initialization_reuse.json','bc_revalidation.csv','auxiliary_accounting.json','auxiliary_batches.jsonl')),
            (control,'continued_bc',('manifest.json','complete.json','validation.csv','continuation_accounting.json','auxiliary_batches.jsonl'))]:
            dest=staging/label/f'seed{seed}';dest.mkdir(parents=True)
            for name in names:shutil.copy2(root/'runs'/f'seed{seed}'/name,dest/name)
    write_zip(staging/'repeated_trajectories.zip',traces)
    for name,data in diagnostics.items():(staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    replay_evidence={f'{i}/{p.relative_to(root)}':p for i,root in enumerate((args.campaign,args.finish)) for p in root.rglob('*.json')
        if any(part in ('replay','replay_sampled','rollouts','demo') for part in p.relative_to(root).parts)}
    write_zip(staging/'replay_evidence.zip',replay_evidence)
    for name,data in [('video_inventory',videos),('demo_index',demos),('reused_video_references',list(references.values()))]:
        (staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as z:z.writestr('manifest.json',json.dumps(files,indent=2))
    for name,info in files.items():require(Path(name).stat().st_size==info['bytes'] and sha(Path(name))==info['sha256'],'Engineering evidence changed during archive')
    updates=sum(r['joint_optimizer_steps'] for r in comparison['costs'])
    result=dict(verified_sha256=True,engineering_only=True,files=len(files),bytes=sum(r['bytes'] for r in files.values()),
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        engineering_ppo_transitions=12288,prior_training_only_attempt_transitions=12288,total_engineering_ppo_transitions=24576,new_initialization_updates=0,inherited_initialization_updates=30000,
        joint_optimizer_steps=updates,auxiliary_bc_minibatches=updates,auxiliary_sample_exposures=updates*256,
        continued_bc_optimizer_steps=sum(r['matched_pure_bc_optimizer_steps'] for r in comparison['costs']),
        continued_bc_ppo_transitions=0,total_repeated_policy_episodes=360,total_exact_pairs=180,
        raw_videos=27,demos=8,reused_raw_videos=2,finalizer_sha256=sha(Path(__file__)),verified_at=time.time())
    frozen=[*ROOT.glob('src/rl_project/*.py')]
    frozen.extend(ROOT/'scripts'/name for name in [
        'run_budget_engineering.py','finish_budget_engineering.py','verify_budget_prefix.py','verify_budget_preflight.py',
        'continue_budget_bc_control.py','run_budget_bc_controls.py','compare_budget_bc.py','build_budget_demo.py',
        'run_visual_pilots.py','run_kl_experiment.py','run_rebaseline_5090.py','audit_kl_pair.py','summarize_ladder.py',
        'diagnose_bowl_policy.py','replay_ladder.py','replay_bc_initialization.py','build_bc_demo.py','build_drawer_demo.py',
        'archive_bc_results.py','archive_bc_lr_results.py','archive_aux_bc_preflight.py','run_aux_bc_controls.py',
        'continue_aux_bc_control.py','compare_aux_bc.py','archive_budget_preflight.py'])
    proof=dict(passed=True,engineering_only=True,seeds=cfg['seeds'],steps_per_seed=4096,exact_prefix_steps=2048,
        prefix_seeds_exact=3,independent_prefix_evaluation_episodes=30,repeated_policy_episodes=360,
        exact_trajectory_pairs=180,probability_models_checked=9,matched_bc_controls_verified=3,
        new_initialization_updates=0,storage_scope='single_host',independent_second_copy=False,
        frozen_source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(frozen))},
        prefix_verification_sha256=sha(staging/'prefix_verification.json'),
        finish_verification_sha256=sha(staging/'finish_verification.json'),
        stage_summary_sha256=sha(staging/'audit/summary.json'))
    (staging/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    shutil.copytree(args.campaign/'prefix_checks',staging/'prefix_checks')
    (staging/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},indent=2)+'\n')
    staging.rename(args.output);print(json.dumps(dict(output=str(args.output),**result)))


if __name__=='__main__':main()
