"""Archive completed KL research evidence while retaining raw media outside Git."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--backup-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for path in (args.run / 'status.json', args.run / 'supplement/status.json'):
        status = json.loads(path.read_text())
        if status['phase'] != 'complete' or any(r['exit_code'] for r in status['completed']):
            raise ValueError('Experiment or supplemental recording incomplete')
    summary = json.loads((args.run / 'audit/summary.json').read_text())
    comparison = json.loads((args.run / 'comparison/comparison.json').read_text())
    if (summary['config']['engineering_smoke'] or summary['config']['seeds'] != [601, 602, 603]
            or summary['config']['steps'] != 1003520
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']] != [r['success_rate'] for r in summary['seeds']]):
        raise ValueError('Unexpected completed research protocol or mismatched scores')
    backup = json.loads(args.backup_manifest.read_text())
    for entry in backup:
        path = Path(entry['path'])
        if path.stat().st_size != entry['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f"Backup mismatch: {path}")
    videos, stills = [], []
    roots = [('treatment', args.run), ('control_supplement', args.control / 'additional_replay')]
    for group, root in roots:
        for record in sorted(root.rglob('replay.json')):
            data = json.loads(record.read_text())
            seed = data['seed']
            if sorted(e['initial_state_id'] for e in data['episodes']) != [30, 31, 32]:
                raise ValueError('Supplementary replay changed the fixed state coverage')
            if group == 'treatment' and data['checkpoint_kind'] == 'final':
                rows = list(csv.DictReader((args.run / 'runs' / f'seed{seed}' / 'validation.csv').open()))
                last = max(int(r['evaluation']) for r in rows)
                final = {int(r['initial_state_id']): r for r in rows if int(r['evaluation']) == last}
                model_sha = next(s['checkpoint_sha256']['final_model.zip'] for s in summary['seeds'] if s['seed'] == seed)
                if model_sha != data['model_sha256']:
                    raise ValueError('Replay used a different final model')
                for episode in data['episodes']:
                    observed = final[episode['initial_state_id']]
                    if (episode['final']['is_success'] != bool(float(observed['success']))
                            or abs(episode['final']['goal_gap'] - float(observed['goal_gap'])) > 1e-7):
                        raise ValueError('Final replay disagrees with the fixed validation')
            for episode in data['episodes']:
                path = record.parent / f"state_{episode['initial_state_id']}.mp4"
                frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
                if frames != episode['steps'] + 1:
                    raise ValueError('Incomplete replay frames')
                videos.append(dict(group=group, path=str(path), seed=seed,
                    initial_state_id=episode['initial_state_id'], checkpoint_steps=data['checkpoint_steps'],
                    action_mode=data['action_mode'], selection=data.get('selection', 'predetermined first seed'),
                    frames=frames, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if group == 'treatment' and data['checkpoint_kind'] == 'final':
                stills.extend((p, Path(f'seed{seed}') / p.name) for p in record.parent.glob('state_30_*.png'))
    if len(videos) != 51:
        raise ValueError('Expected 45 treatment and 6 additional control raw videos')
    demos = []
    for path in sorted((args.run / 'demo').glob('*.mp4')):
        data = json.loads(path.with_suffix('.json').read_text())
        if imageio_ffmpeg.count_frames_and_secs(str(path))[0] != data['frames']:
            raise ValueError('Incomplete composed video')
        demos.append(dict(data, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if len(demos) != 6:
        raise ValueError('Missing paired or progression demo')
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in ('audit', 'comparison'):
        shutil.copytree(args.run / folder, args.output / folder)
    for path, name in [(args.run / 'status.json', 'status.json'),
                       (args.run / 'paired_protocol.json', 'paired_protocol.json'),
                       (args.run / 'supplement/status.json', 'supplement_status.json')]:
        shutil.copy2(path, args.output / name)
    for source, relative in stills:
        target = args.output / 'stills' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (args.output / 'video_inventory.json').write_text(json.dumps(videos, indent=2)+'\n')
    (args.output / 'demo_index.json').write_text(json.dumps(demos, indent=2)+'\n')
    with zipfile.ZipFile(args.output / 'backup_manifest.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json', args.backup_manifest.read_bytes())
    verified = dict(files=len(backup), bytes=sum(x['bytes'] for x in backup), verified_sha256=True,
                    scope='All KL drawer outputs including engineering smoke and retained analysis draft; additional control replays')
    (args.output / 'backup_verified.json').write_text(json.dumps(verified, indent=2)+'\n')
    print(json.dumps(dict(verified, research_training_runs=3, research_transitions=3010560,
                         raw_videos=len(videos), composed_videos=len(demos))))


if __name__ == '__main__':
    main()
