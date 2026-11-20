"""Verify server-local engineering integrity and archive small PPO evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import zipfile

import imageio_ffmpeg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    stage=args.stage
    manifest=json.loads(args.manifest.read_text());files=manifest['files']
    actual={str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()}
    if actual!=set(files):raise ValueError('Incomplete or unexpected local backup')
    for name,expected in files.items():
        path=stage/name
        if digest(path)!=expected['sha256'] or path.stat().st_size!=expected['bytes']:
            raise ValueError(f'Backup mismatch: {name}')
    summary=json.loads((stage/'audit/summary.json').read_text())
    config=summary['config']
    verification=json.loads((stage/'verification.json').read_text())
    if (config['experiment']!='bowl_prefix_curriculum_target_kl_v1' or not config['engineering_smoke']
            or config['seeds']!=[997,998,999] or config['steps']!=2048 or not verification['passed']
            or not verification['deterministic_repeat_exact'] or not verification['sampled_repeat_exact']):
        raise ValueError('Not completed curriculum engineering evidence')
    for mode in ('deterministic','sampled'):
        first,second=stage/f'diagnosis_{mode}',stage/f'diagnosis_{mode}_repeat'
        paths=sorted(first.glob('*_trajectory.json'))
        expected={f'seed{s}_state{i}_trajectory.json' for s in config['seeds'] for i in config['eval_state_ids']}
        if {p.name for p in paths}!=expected or {p.name for p in second.glob('*_trajectory.json')}!=expected:
            raise ValueError('Repeated trajectory coverage differs')
        if any(p.read_bytes()!=(second/p.name).read_bytes() for p in paths):
            raise ValueError('Repeated engineering trajectory differs')
    videos=[]
    for replay in sorted(stage.rglob('replay.json')):
        data=json.loads(replay.read_text())
        if data['seed']!=997 or [r['initial_state_id'] for r in data['episodes']]!=[30,31,32]:
            raise ValueError('Engineering replay state coverage changed')
        for episode in data['episodes']:
            path=replay.parent/f"state_{episode['initial_state_id']}.mp4"
            frames,_=imageio_ffmpeg.count_frames_and_secs(str(path))
            if frames!=episode['steps']+1 or not 1<=episode['steps']<=250:
                raise ValueError(f'Incomplete engineering video: {path}')
            videos.append(dict(path=str(path.relative_to(stage)),frames=frames,sha256=digest(path)))
    if {str(p.relative_to(stage)) for p in stage.rglob('*.mp4')}!={r['path'] for r in videos}:
        raise ValueError('Unexpected or missing engineering video')
    if len(videos)!=9:raise ValueError('Expected all nine engineering videos')
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(stage/'audit',args.output/'audit')
    for name in ('status.json','verification_status.json','paired_protocol.json','verification.json','training_observations.npz'):
        shutil.copy2(stage/name,args.output/name)
    for seed in config['seeds']:
        destination=args.output/f'seed{seed}';destination.mkdir()
        for name in ('progress.csv','optimizer_steps.json','manifest.json','complete.json','curriculum_counters.json'):
            shutil.copy2(stage/'runs'/f'seed{seed}'/name,destination/name)
    for mode in ('deterministic','sampled'):
        directory=stage/f'diagnosis_{mode}'
        shutil.copy2(directory/'summary.json',args.output/f'diagnosis_{mode}.json')
        with zipfile.ZipFile(args.output/f'diagnosis_{mode}_trajectories.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
            hashes={}
            for path in sorted(directory.glob('*_trajectory.json')):
                archive.writestr(path.name,path.read_bytes());hashes[path.name]=digest(path)
            archive.writestr('sha256.json',json.dumps(hashes,indent=2)+'\n')
    with zipfile.ZipFile(args.output/'backup_manifest.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json',args.manifest.read_bytes())
    (args.output/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
    result=dict(files=len(files),bytes=sum(r['bytes'] for r in files.values()),verified_sha256=True,
                engineering_only=True,raw_videos=len(videos),storage_scope='single_host',
                independent_second_copy=False,verification_host=socket.gethostname())
    (args.output/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
