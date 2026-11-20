"""Archive the complete shared-initialization PPO rate comparison without training."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import socket
import statistics
import time
import zipfile
import imageio_ffmpeg
from archive_bc_results import sha,read,require,completed,validation,check_zip,check_diagnosis,write_zip
from compare_bc_lr import compare
from build_bc_lr_demo import panels
from rl_project.bc_lr_train import validate_config
from rl_project.bc_lr_audit import audit_reuse
from rl_project.bc_audit import audit_bc_run
from rl_project.paths import ROOT

FORMAL_COMMIT='a212f4a3db5b3cc7223179b92a463ab7b9bcf790'
CONFIG=ROOT/'configs/native-5090/bc-learning-rate/formal.json'


def raw_inventory(stage,cfg,primary):
    seed=cfg['seeds'][0];run=stage/'runs'/f'seed{seed}'
    specs={'replay':('final',cfg['steps'],'deterministic',run/'final_model.zip')}
    for mode in ('deterministic','sampled'):
        for step in cfg['retained_steps']:
            specs[f'rollouts/step{step}_{mode}']=('latest',step,mode,run/'checkpoints'/f'step{step}'/'latest_model.zip')
    records=list(stage.rglob('replay.json'))
    require({str(p.parent.relative_to(stage)) for p in records}==set(specs),'Missing prespecified PPO replay group')
    videos=[]
    for path in sorted(records):
        data=read(path);kind,step,mode,model=specs[str(path.parent.relative_to(stage))]
        require(data['seed']==seed and [r['initial_state_id'] for r in data['episodes']]==[30,31,32]
                and data['checkpoint_kind']==kind and data['checkpoint_steps']==step and data['action_mode']==mode
                and data['model_sha256']==sha(model) and data['training_fingerprint']==cfg['fingerprint']
                and data['replay_fingerprint']==cfg['fingerprint'],'Replay identity/provenance differs')
        for episode in data['episodes']:
            state=episode['initial_state_id'];video=path.parent/f'state_{state}.mp4'
            frames,_=imageio_ffmpeg.count_frames_and_secs(str(video))
            require(frames==episode['steps']+1 and episode['return']==float(episode['final']['is_success']),'Incomplete/native-invalid replay')
            if kind=='final':
                original=primary[seed][state]
                require(float(original['success'])==episode['final']['is_success']
                        and abs(float(original['goal_gap'])-episode['final']['goal_gap'])<=1e-7,'Video differs from primary score')
            videos.append(dict(path=str(video),seed=seed,initial_state_id=state,frames=frames,sha256=sha(video),
                               checkpoint_kind=kind,checkpoint_steps=step,action_mode=mode,model_sha256=data['model_sha256']))
    require(len(videos)==3*len(specs),'Wrong raw replay count')
    return videos


def demo_inventory(stage,cfg,expected):
    require({p.stem for p in (stage/'demo').glob('*.mp4')}==set(expected),'Missing prespecified demo')
    demos=[];references={}
    for video in sorted((stage/'demo').glob('*.mp4')):
        data=read(video.with_suffix('.json'));frames,_=imageio_ffmpeg.count_frames_and_secs(str(video))
        require(data['seed']==cfg['seeds'][0] and data['state']==30 and data['task']=='place_bowl'
                and data['fps']==20 and data['frames']==frames
                and len({r['initial_sha256'] for r in data['sources']})==1
                and [(ROOT/r['video']).resolve() for r in data['sources']]==[(p/'state_30.mp4').resolve() for p in expected[video.stem]],'Demo identity/source order differs')
        for source in data['sources']:
            raw=ROOT/source['video'];replay=read(raw.parent/'replay.json')
            episode=next(r for r in replay['episodes'] if r['initial_state_id']==30)
            require(source['model_sha256']==replay['model_sha256'] and source['initial_sha256']==sha(raw.parent/'state_30_initial.png')
                    and source['steps']==episode['steps'] and source['native_success']==episode['final']['is_success'],'Demo source changed')
            if not raw.resolve().is_relative_to(stage.resolve()):
                references[str(raw.resolve())]=dict(path=str(raw.resolve()),sha256=sha(raw),model_sha256=replay['model_sha256'],
                    replay_sha256=sha(raw.parent/'replay.json'),reused_existing_video=True,new_raw_video=False)
        require(frames==max(s['steps'] for s in data['sources'])+1,'Incomplete demo')
        demos.append(dict(data,path=str(video),sha256=sha(video)))
    return demos,list(references.values())


def validate_stage(stage,campaign):
    completed(campaign,6)
    require(campaign['active_pid'] is None and campaign['project_commit']==FORMAL_COMMIT
            and campaign['runner_sha256']==sha(ROOT/'scripts/run_bc_lr_campaign.py')
            and campaign['config_sha256']==sha(CONFIG) and campaign['new_supervised_updates']==0,'Campaign provenance differs')
    completed(read(stage/'status.json'),8)
    summary=read(stage/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    require(not cfg['engineering_smoke'] and cfg==read(CONFIG) and cfg['seeds']==[701,702,703]
            and cfg['steps']==1003520 and cfg['horizon']==250
            and campaign['summary_sha256']==sha(stage/'audit/summary.json')
            and campaign['engineering_verification_sha256']==sha(ROOT/'doc/results/bc_learning_rate/libero_preflight/verification.json')
            and campaign['shared_bc_source_runs']==cfg['bc_reuse']['source_runs']
            and [r['seed'] for r in summary['seeds']]==cfg['seeds'],'Not the complete frozen method 15 group')
    control=(ROOT/cfg['control_runs']).parent;old=read(control/'audit/summary.json');paired=read(stage/'paired_protocol.json')
    require(not paired['engineering_smoke'] and paired['algorithm_change']=={'learning_rate':[.0003,.00003]},'Unexpected intervention')
    triple,episodes=compare(stage)
    require(triple==read(stage/'lr_comparison/comparison.json'),'Actual paired comparison differs')
    recorded=list(csv.DictReader((stage/'lr_comparison/paired.csv').open()))
    require(len(recorded)==len(episodes)==30,'Missing paired episode')
    for a,b in zip(recorded,episodes):
        require(set(a)==set(b) and all(float(a[k])==b[k] for k in b),'Paired CSV differs from actual validation')
    primary=read(stage/'comparison/comparison.json')
    require(primary['treatment_summary_sha256']==sha(stage/'audit/summary.json')
            and primary['control_summary_sha256']==sha(control/'audit/summary.json'),'Changed primary comparison source')
    validations={'bc':{},'ppo':{}};models={'bc':{},'ppo':{}}
    for row in summary['seeds']:
        seed=row['seed'];run=stage/'runs'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(not manifest['project_dirty'] and manifest['project_commit']==FORMAL_COMMIT and manifest['config']==cfg
                and row['actual_model_steps']==row['steps']==cfg['steps'] and row['parameter_count']==997711
                and read(run/'complete.json')['timesteps']==cfg['steps'],'Training provenance/budget differs')
        actual=audit_bc_run(run,cfg,seed);reuse=audit_reuse(run,cfg,seed)
        audit=next(r for r in paired['treatment'] if r['seed']==seed)
        require(actual==row['bc_initialization']==audit['bc_initialization'] and reuse==row['bc_reuse']==audit['bc_reuse'],'Actual initialization accounting differs')
        for name,key in [('final_model.zip','model_sha256'),('final_vecnormalize.pkl','normalization_sha256')]:
            require(sha(run/name)==row['checkpoint_sha256'][name]==audit[key],'Changed treatment checkpoint')
            ref=next(r for r in paired['controls'] if r['seed']==seed)
            require(sha(control/'runs'/f'seed{seed}'/name)==ref[key],'Changed control checkpoint')
        models['bc'][str(seed)]=actual['bc_model_sha256'];models['ppo'][str(seed)]=audit['model_sha256']
        validations['bc'][seed]=validation(run/'bc_validation.csv',0,cfg['eval_state_ids'])
        validations['ppo'][seed]=validation(run/'validation.csv',cfg['steps'],cfg['eval_state_ids'])
        training=[]
        for path in run.glob('train_*.monitor.csv'):
            with path.open() as stream:training.extend(csv.DictReader(line for line in stream if not line.startswith('#')))
        require(len(training)==row['training_episodes'] and sum(r['is_success']=='True' for r in training)==row['training_successes'],'Training native counts differ')
    scores=[r['success_rate'] for r in summary['seeds']]
    require(summary['mean_success_rate']==statistics.mean(scores) and summary['sample_std_success_rate']==statistics.stdev(scores)
            and summary['stable_pass']==(statistics.mean(scores)>=.8 and min(scores)>=.6)
            and campaign['stable_pass']==summary['stable_pass'] and campaign['observed_feasible']==summary['observed_feasible']
            and campaign['bc_mean_success_rate']==triple['mean_bc_only_success_rate'],'Wrong aggregate decision')
    check_zip(stage/'audit/evidence.zip');check_zip(stage/'comparison/optimizer_evidence.zip')
    diagnostics={}
    for mode in ('deterministic','sampled'):
        diagnostics[f'diagnosis_{mode}']=check_diagnosis(stage/f'diagnosis_{mode}',cfg,'ppo',mode,models['ppo'],validations['ppo'])
        # These are historical evaluations of byte-identical BC checkpoints, with their original config retained.
        diagnostics[f'bc_{mode}_reference']=check_diagnosis(control/f'bc_{mode}',old['config'],'bc',mode,models['bc'],validations['bc'])
    return summary,validations,diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'doc/results/bc_learning_rate/final');args=parser.parse_args()
    base=ROOT/'outputs/bc_learning_rate';stage=base/'formal'
    if args.output.exists():raise FileExistsError(args.output)
    summary,primary,diagnostics=validate_stage(stage,read(base/'campaign_status.json'));cfg=summary['config']
    videos=raw_inventory(stage,cfg,primary['ppo'])
    expected={name+'_state30':[p for _,p in clips] for name,_,clips in panels(stage,cfg)}
    demos,references=demo_inventory(stage,cfg,expected)
    require(len(videos)==15 and len(demos)==6 and {str(p) for p in stage.rglob('*.mp4')}=={r['path'] for r in videos+demos},'Unexpected video inventory')
    old_archive=ROOT/'doc/results/bc_initialization/final'
    old_videos={str(Path(r['path']).resolve()):r for r in read(old_archive/'video_inventory.json')}
    for ref in references:
        require(ref['path'] in old_videos and ref['sha256']==old_videos[ref['path']]['sha256']
                and ref['model_sha256']==old_videos[ref['path']]['model_sha256'],'Changed historical video source')
    files={str(p.relative_to(stage)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(stage.rglob('*')) if p.is_file()}
    staging=args.output.with_name(f'.final-staging-{time.time_ns()}');staging.mkdir(parents=True,exist_ok=False)
    for name in ('audit','comparison','lr_comparison'):shutil.copytree(stage/name,staging/name)
    for name in ('status.json','paired_protocol.json'):shutil.copy2(stage/name,staging/name)
    shutil.copy2(base/'campaign_status.json',staging/'campaign_status.json')
    control=(ROOT/cfg['control_runs']).parent
    for name,data in diagnostics.items():
        (staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
        folder=control/name.removesuffix('_reference') if name.endswith('_reference') else stage/name
        traces={p.name:p for p in folder.glob('*_trajectory.json')};require(len(traces)==30,'Missing diagnostic trace')
        write_zip(staging/f'{name}_trajectories.zip',traces)
    for seed in cfg['seeds']:
        folder=staging/f'seed{seed}';folder.mkdir()
        for name in ('manifest.json','optimizer_steps.json','bc_initialization.json','bc_validation.csv','bc_metrics.jsonl','progress.csv','initialization_reuse.json','bc_revalidation.csv'):
            shutil.copy2(stage/'runs'/f'seed{seed}'/name,folder/name)
    write_zip(staging/'replay_evidence.zip',{str(p.relative_to(stage)):p for p in stage.rglob('*.json') if p.relative_to(stage).parts[0] in ('replay','rollouts','demo')})
    for name,data in [('video_inventory',videos),('demo_index',demos),('reused_video_references',references)]:
        (staging/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json',json.dumps(dict(files=files),indent=2))
    for name,row in files.items():
        require((stage/name).stat().st_size==row['bytes'] and sha(stage/name)==row['sha256'],'Source changed during archive')
    result=dict(files=len(files),bytes=sum(r['bytes'] for r in files.values()),verified_sha256=True,
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        research_training_runs=3,steps_per_seed=1003520,new_supervised_initialization_phases=0,new_supervised_updates=0,
        shared_historical_initialization_phases=3,shared_historical_supervised_updates=30000,
        shared_demonstration_transitions=6369,shared_historical_teacher_collection_physical_steps=13238,
        raw_videos=15,demos=6,reused_raw_videos=len(references),finalizer_sha256=sha(Path(__file__)),verified_at=time.time(),
        control_archive_manifest_sha256=sha(old_archive/'archive_sha256.json'))
    (staging/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},indent=2)+'\n')
    if args.output.exists():raise FileExistsError(args.output)
    staging.rename(args.output);print(json.dumps(dict(output=str(args.output),**result)))


if __name__=='__main__':main()
