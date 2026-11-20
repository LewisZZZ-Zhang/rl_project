"""Archive verified sparse-KL engineering evidence on the 5090 host."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import zipfile
import imageio_ffmpeg
from rl_project.sparse_kl_train import validate_config


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    stage=args.stage;summary=json.loads((stage/'audit/summary.json').read_text());cfg=summary['config'];validate_config(cfg)
    verification=json.loads((stage/'verification.json').read_text());status=json.loads((stage/'status.json').read_text())
    if (not cfg['engineering_smoke'] or cfg['seeds']!=[997,998,999] or cfg['steps']!=2048
            or status['phase']!='complete' or len(status['completed'])!=6 or any(x['exit_code'] for x in status['completed'])
            or not verification['passed'] or verification['repeated_episodes']!=60):raise ValueError('Incomplete engineering stage')
    expected={f'seed{s}_{mode}_state{i}_repeat{r}.json' for s in cfg['seeds'] for mode in ('deterministic','sampled') for i in cfg['eval_state_ids'] for r in range(2)}
    expected|={f'reward_control_state{i}.json' for i in range(4)}|{'reward_zero_action_timeout.json'}
    if set(verification['trajectory_sha256'])!=expected:raise ValueError('Missing repeat or reward coverage')
    for name,digest in verification['trajectory_sha256'].items():
        path=stage/'verification_trajectories'/name
        if sha(path)!=digest:raise ValueError('Verification trajectory changed')
        if name.endswith('_repeat1.json') and path.read_bytes()!=path.with_name(name.replace('_repeat1','_repeat0')).read_bytes():
            raise ValueError('Repeated trajectories differ')
    videos=[]
    for record in sorted(stage.rglob('replay.json')):
        d=json.loads(record.read_text())
        if d['seed']!=997 or [r['initial_state_id'] for r in d['episodes']]!=[30,31,32]:raise ValueError('Unexpected video coverage')
        for episode in d['episodes']:
            path=record.parent/f"state_{episode['initial_state_id']}.mp4"
            frames,_=imageio_ffmpeg.count_frames_and_secs(str(path))
            if frames!=episode['steps']+1:raise ValueError('Video frame mismatch')
            videos.append(dict(path=str(path.relative_to(stage)),frames=frames,sha256=sha(path)))
    if len(videos)!=9 or {r['path'] for r in videos}!={str(p.relative_to(stage)) for p in stage.rglob('*.mp4')}:raise ValueError('Incomplete video set')
    files={str(p.relative_to(stage)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(stage.rglob('*')) if p.is_file()}
    for name,row in files.items():
        if sha(stage/name)!=row['sha256']:raise ValueError('Files changed during integrity check')
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(stage/'audit',args.output/'audit')
    for name in ('status.json','paired_protocol.json','verification.json','training_observations.npz'):
        shutil.copy2(stage/name,args.output/name)
    for seed in cfg['seeds']:
        target=args.output/f'seed{seed}';target.mkdir()
        for name in ('progress.csv','optimizer_steps.json','manifest.json','complete.json'):
            shutil.copy2(stage/'runs'/f'seed{seed}'/name,target/name)
    with zipfile.ZipFile(args.output/'verification_trajectories.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(expected):z.writestr(name,(stage/'verification_trajectories'/name).read_bytes())
        z.writestr('sha256.json',json.dumps(verification['trajectory_sha256'],indent=2))
    with zipfile.ZipFile(args.output/'backup_manifest.zip','x',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('manifest.json',json.dumps(dict(files=files),indent=2))
    (args.output/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
    result=dict(files=len(files),bytes=sum(x['bytes'] for x in files.values()),verified_sha256=True,
                engineering_only=True,raw_videos=9,storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname())
    (args.output/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
