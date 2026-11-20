"""Archive complete BC/PPO engineering gates, keeping models and videos off Git."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import time
import zipfile
import imageio_ffmpeg
from rl_project.bc_train import validate_config
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--checks',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    summary=read(args.stage/'audit/summary.json');cfg=summary['config']
    validate=validate_config
    if 'bc_reuse' in cfg:
        from rl_project.bc_lr_train import validate_config as validate
    validate(cfg)
    status=read(args.stage/'status.json');checks_status=read(args.checks/'status.json');verify=read(args.checks/'verification.json')
    if (not cfg['engineering_smoke'] or cfg['steps']!=2048 or cfg['horizon']!=250 or cfg['seeds']!=[997,998,999]
            or status['phase']!='complete' or len(status['completed'])!=6 or any(r['exit_code'] for r in status['completed'])
            or checks_status['phase']!='complete' or len(checks_status['completed'])!=8 or any(r['exit_code'] for r in checks_status['completed'])
            or not verify['passed'] or verify['repeated_policy_episodes']!=240 or verify['exact_pairs']!=120
            or verify['stage_summary_sha256']!=sha(args.stage/'audit/summary.json')):raise ValueError('Incomplete engineering evidence')
    for row in verify['models']:
        run=args.stage/'runs'/f"seed{row['seed']}";prefix=row['checkpoint']
        if sha(run/f'{prefix}_model.zip')!=row['model_sha256'] or sha(run/f'{prefix}_vecnormalize.pkl')!=row['normalization_sha256']:
            raise ValueError('Verified actual model changed')
    if {(r['seed'],r['checkpoint']) for r in verify['models']}!={(s,p) for s in (997,998,999) for p in ('bc','final')}:
        raise ValueError('Missing checkpoint coverage')
    trajectory_sources={}
    if {(g['kind'],g['mode']) for g in verify['groups']}!={(k,m) for k in ('bc','ppo') for m in ('deterministic','sampled')}:
        raise ValueError('Missing diagnostic condition')
    for group in verify['groups']:
        name=f"{group['kind']}_{group['mode']}";a=args.checks/f'{name}_repeat0';b=args.checks/f'{name}_repeat1'
        if sha(a/'summary.json')!=group['summary_sha256'] or (a/'summary.json').read_bytes()!=(b/'summary.json').read_bytes():
            raise ValueError('Repeated summary changed')
        if len(group['trajectory_sha256'])!=30:raise ValueError('Missing diagnostic episode')
        for filename,digest in group['trajectory_sha256'].items():
            if sha(a/filename)!=digest or (a/filename).read_bytes()!=(b/filename).read_bytes():raise ValueError('Repeated trajectory changed')
            for repeat,folder in [(0,a),(1,b)]:trajectory_sources[f'{name}_repeat{repeat}/{filename}']=folder/filename
    videos=[]
    replay_files=list(args.stage.rglob('replay.json'))+list(args.checks.rglob('replay.json'))
    if len(replay_files)!=5:raise ValueError('Missing prespecified raw replay group')
    for path in sorted(replay_files):
        replay=read(path)
        if replay['seed']!=997 or [r['initial_state_id'] for r in replay['episodes']]!=[30,31,32]:raise ValueError('Wrong replay selection')
        step=replay['checkpoint_steps'];kind=replay['checkpoint_kind'];run=args.stage/'runs/seed997'
        if kind=='bc':model=run/'bc_model.zip';expected_step=0
        elif kind=='final':model=run/'final_model.zip';expected_step=2048
        elif kind=='latest':model=run/'checkpoints/step1024/latest_model.zip';expected_step=1024
        else:raise ValueError('Unexpected checkpoint kind')
        if step!=expected_step or replay['model_sha256']!=sha(model):raise ValueError('Replay checkpoint differs')
        for episode in replay['episodes']:
            video=path.parent/f"state_{episode['initial_state_id']}.mp4"
            frames,_=imageio_ffmpeg.count_frames_and_secs(str(video))
            if frames!=episode['steps']+1:raise ValueError('Incomplete raw video')
            videos.append(dict(path=str(video),frames=frames,sha256=sha(video),checkpoint_kind=kind,checkpoint_steps=step,
                action_mode=replay['action_mode'],initial_state_id=episode['initial_state_id']))
    demos=[]
    expected={'bc_vs_bc_ppo_state30','progress_state30','exploration_bc_state30','exploration_step1024_state30'}
    if {p.stem for p in (args.stage/'demo').glob('*.mp4')}!=expected:raise ValueError('Missing paired engineering demo')
    for path in sorted((args.stage/'demo').glob('*.mp4')):
        meta=read(path.with_suffix('.json'));frames,_=imageio_ffmpeg.count_frames_and_secs(str(path))
        if frames!=meta['frames'] or meta['seed']!=997 or meta['task']!='place_bowl' or meta['state']!=30:
            raise ValueError('Demo identity or timing differs')
        for source in meta['sources']:
            original=ROOT/source['video'];record=read(original.parent/'replay.json')
            if source['model_sha256']!=record['model_sha256'] or source['initial_sha256']!=sha(original.parent/'state_30_initial.png'):
                raise ValueError('Demo source changed')
        demos.append(dict(meta,path=str(path),sha256=sha(path)))
    actual={str(p) for root in (args.stage,args.checks) for p in root.rglob('*.mp4')}
    if len(videos)!=15 or actual!={r['path'] for r in videos+demos}:raise ValueError('Raw/demo inventory mismatch')
    manifest=[dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
              for root in (args.stage,args.checks) for p in sorted(root.rglob('*')) if p.is_file()]
    if args.output.exists():raise FileExistsError(args.output)
    staging=args.output.with_name(f'.preflight-staging-{time.time_ns()}');staging.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.stage/'audit',staging/'audit')
    for source,name in [(args.stage/'paired_protocol.json','paired_protocol.json'),(args.stage/'status.json','stage_status.json'),
                        (args.checks/'status.json','verification_status.json'),(args.checks/'verification.json','verification.json')]:shutil.copy2(source,staging/name)
    for seed in cfg['seeds']:
        run=args.stage/'runs'/f'seed{seed}';target=staging/f'seed{seed}';target.mkdir()
        for name in ('manifest.json','optimizer_steps.json','bc_initialization.json','bc_validation.csv','bc_metrics.jsonl','progress.csv'):
            shutil.copy2(run/name,target/name)
        if 'bc_reuse' in cfg:
            for name in ('initialization_reuse.json','bc_revalidation.csv'):shutil.copy2(run/name,target/name)
    with zipfile.ZipFile(staging/'repeated_trajectories.zip','x',zipfile.ZIP_DEFLATED) as z:
        hashes={}
        for name,p in sorted(trajectory_sources.items()):z.writestr(name,p.read_bytes());hashes[name]=sha(p)
        z.writestr('sha256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as z:z.writestr('manifest.json',json.dumps(manifest,indent=2))
    (staging/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n');(staging/'demo_index.json').write_text(json.dumps(demos,indent=2)+'\n')
    for row in manifest:
        p=Path(row['path'])
        if p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:raise ValueError('Source changed during archive')
    result=dict(files=len(manifest),bytes=sum(r['bytes'] for r in manifest),verified_sha256=True,engineering_only=True,
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),raw_videos=15,demos=4)
    if 'bc_reuse' in cfg:
        if not all(r['bc_reuse']['verified'] and r['bc_reuse']['new_supervised_updates']==0 for r in summary['seeds']):
            raise ValueError('Missing actual reuse accounting')
        result['new_supervised_updates']=0
        result['initialization_reused']=True
    (staging/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n');staging.rename(args.output);print(json.dumps(result))


if __name__=='__main__':main()
