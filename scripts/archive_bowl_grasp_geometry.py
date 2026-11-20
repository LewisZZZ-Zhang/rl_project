"""Archive completed engineering evidence after verifying a remote file manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import imageio.v2 as imageio


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    files=manifest['files']
    if manifest['file_count']!=len(files) or manifest['total_bytes']!=sum(r['bytes'] for r in files.values()):
        raise ValueError('Invalid manifest counts')
    videos=[];payload={}
    for name,expected in files.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid manifest path')
        path=args.root/relative
        if path.stat().st_size!=expected['bytes'] or digest(path)!=expected['sha256']:
            raise ValueError(f'Local/remote mismatch: {name}')
        if path.suffix=='.mp4':
            trace=path.with_name(path.stem+'_trajectory.json')
            expected_frames=len(json.loads(trace.read_text())['trajectory'])+1
            reader=imageio.get_reader(path)
            try:frames=reader.count_frames()
            finally:reader.close()
            if frames!=expected_frames:raise ValueError(f'Incomplete video: {name}')
            videos.append(dict(path=name,frames=frames,**expected))
        elif path.suffix in ('.json','.py'):
            payload[name]=path.read_bytes()
        else:raise ValueError(f'Unreviewed artifact: {name}')
    summaries={}
    for name in files:
        if Path(name).name!='summary.json':continue
        summary=json.loads(payload[name]);directory=Path(name).parent
        if not summary.get('engineering_only',summary.get('protocol',{}).get('engineering_only',False)):
            raise ValueError(f'Not labeled engineering: {name}')
        for row in summary.get('episodes',[]):
            if 'trajectory_sha256' not in row:continue
            if 'repeat' in row:
                basename=f"{row['label']}_state{row['initial_state_id']}_repeat{row['repeat']}_trajectory.json"
            elif 'label' in row:
                basename=f"{row['label']}_state{row['initial_state_id']}_trajectory.json"
            elif 'probe' in row:
                suffix='contacts' if 'replay_exact' in row else 'trajectory'
                basename=f"{row['probe']}_state{row['initial_state_id']}_{suffix}.json"
            else:
                # Orientation probes encode the yaw in their filename.
                basename=f"yaw{row['yaw_degrees']}_state{row['initial_state_id']}_trajectory.json"
            key=str(directory/basename)
            if key not in payload or hashlib.sha256(payload[key]).hexdigest()!=row['trajectory_sha256']:
                raise ValueError(f'Trajectory identity mismatch: {key}')
        summaries[str(directory)]=summary
    if not summaries:raise ValueError('No completed evidence')
    args.output.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(args.output/'evidence.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,raw in sorted(payload.items()):archive.writestr(name,raw)
        archive.writestr('sha256.json',json.dumps({name:hashlib.sha256(raw).hexdigest() for name,raw in payload.items()},indent=2)+'\n')
    (args.output/'summaries.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (args.output/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
    (args.output/'backup_verified.json').write_text(json.dumps(dict(
        engineering_only=True,root=str(args.root),file_count=len(files),total_bytes=manifest['total_bytes'],
        remote_manifest_sha256=digest(args.manifest),files=files,video_count=len(videos),
        archive_sha256=digest(args.output/'evidence.zip')),indent=2)+'\n')
    print(json.dumps(dict(files=len(files),bytes=manifest['total_bytes'],videos=len(videos),groups=list(summaries))))


if __name__=='__main__':main()
