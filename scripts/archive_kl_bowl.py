"""Archive one completed matched bowl budget and its fixed replay evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import socket
import zipfile

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--backup-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--storage-scope', choices=('single_host', 'two_hosts'), default='single_host',
                        help='Single-server SHA256 verification is not an independent backup')
    args = parser.parse_args()
    status = json.loads((args.stage / 'status.json').read_text())
    summary = json.loads((args.stage / 'audit/summary.json').read_text())
    comparison = json.loads((args.stage / 'comparison/comparison.json').read_text())
    config = summary['config']
    if (status['phase'] != 'complete' or any(r['exit_code'] for r in status['completed'])
            or config['engineering_smoke'] or config['seeds'] != [701, 702, 703]
            or config['task'] != 'place_bowl' or config['target_kl'] != .02
            or [r['treatment']['final_success_rate'] for r in comparison['seeds']] != [r['success_rate'] for r in summary['seeds']]):
        raise ValueError('Incomplete or mismatched bowl experiment')
    if config['steps'] not in (200704, 1003520):
        raise ValueError('Unexpected bowl budget')
    backup = json.loads(args.backup_manifest.read_text())
    paths = [str(Path(entry['path']).resolve()) for entry in backup]
    actual = {str(path.resolve()) for path in args.stage.rglob('*') if path.is_file()}
    if len(paths) != len(set(paths)) or set(paths) != actual:
        raise ValueError('Backup manifest must cover every stage file exactly once')
    for entry in backup:
        path = Path(entry['path'])
        if path.stat().st_size != entry['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Backup mismatch: {path}')
    rows = list(csv.DictReader((args.stage / 'runs/seed701/validation.csv').open()))
    last = max(int(r['evaluation']) for r in rows)
    expected = {int(r['initial_state_id']):r for r in rows if int(r['evaluation']) == last}
    videos = []
    for path in sorted(args.stage.rglob('replay.json')):
        record = json.loads(path.read_text())
        if record['seed'] != 701 or [e['initial_state_id'] for e in record['episodes']] != [30, 31, 32]:
            raise ValueError('Replay differs from prespecified coverage')
        for episode in record['episodes']:
            if record['checkpoint_kind'] == 'final':
                row = expected[episode['initial_state_id']]
                if (episode['final']['is_success'] != bool(float(row['success']))
                        or abs(episode['final']['goal_gap']-float(row['goal_gap'])) > 1e-7
                        or record['model_sha256'] != summary['seeds'][0]['checkpoint_sha256']['final_model.zip']):
                    raise ValueError('Final replay differs from primary evaluation')
            video = path.parent / f"state_{episode['initial_state_id']}.mp4"
            frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
            if frames != episode['steps']+1:
                raise ValueError('Incomplete replay video')
            videos.append(dict(path=str(video), seed=701, initial_state_id=episode['initial_state_id'],
                action_mode=record['action_mode'], checkpoint_steps=record['checkpoint_steps'],
                frames=frames, sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
    if len(videos) != 15:
        raise ValueError('Missing prespecified raw videos')
    demos = []
    for video in sorted((args.stage / 'demo').glob('*.mp4')):
        record = json.loads(video.with_suffix('.json').read_text())
        if imageio_ffmpeg.count_frames_and_secs(str(video))[0] != record['frames'] or record['task'] != 'place_bowl':
            raise ValueError('Invalid bowl demo')
        demos.append(dict(record, path=str(video), sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
    if len(demos) != (2 if config['steps']==200704 else 4):
        raise ValueError('Missing paired/progression/exploration panels')
    if config.get('experiment') in ('bowl_prefix_curriculum_target_kl_v1','bowl_grasp_clearance_target_kl_v1','bowl_edge_grasp_pose_target_kl_v1','bowl_frozen_siglip_target_kl_v1',
                                    'bowl_gsde_target_kl_v1','bowl_squashed_gsde_target_kl_v1','bowl_native224_siglip_target_kl_v1'):
        campaign = json.loads((args.stage.parent / 'campaign_status.json').read_text())
        if (campaign['phase'] != 'complete' or campaign['active_pid'] is not None
                or any(item['exit_code'] for item in campaign['completed'])
                or campaign['summary_sha256'] != hashlib.sha256((args.stage / 'audit/summary.json').read_bytes()).hexdigest()):
            raise ValueError('Reward campaign has not completed all prespecified analyses')
        for mode in ('deterministic', 'sampled'):
            if not (args.stage / f'diagnosis_{mode}/summary.json').is_file():
                raise ValueError('Missing prespecified reward diagnostic')
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in ('audit', 'comparison'):
        shutil.copytree(args.stage / folder, args.output / folder)
    for name in ('status.json', 'paired_protocol.json'):
        shutil.copy2(args.stage / name, args.output / name)
    stills = args.output / 'stills'
    stills.mkdir()
    for path in (args.stage / 'replay').glob('state_30_*.png'):
        shutil.copy2(path, stills / path.name)
    for mode in ('deterministic', 'sampled'):
        folder = args.stage / f'diagnosis_{mode}'
        if not folder.exists():
            continue
        data = json.loads((folder / 'summary.json').read_text())
        if data['config'] != config or len(data['episodes']) != 30:
            raise ValueError('Diagnostic coverage differs from complete group')
        shutil.copy2(folder / 'summary.json', args.output / f'diagnosis_{mode}.json')
        with zipfile.ZipFile(args.output / f'diagnosis_{mode}_trajectories.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            hashes = {}
            for source in sorted(folder.glob('*_trajectory.json')):
                raw = source.read_bytes()
                archive.writestr(source.name, raw)
                hashes[source.name] = hashlib.sha256(raw).hexdigest()
            if len(hashes) != 30:
                raise ValueError('Missing diagnosis trajectories')
            archive.writestr('sha256.json', json.dumps(hashes, indent=2))
    (args.output / 'video_inventory.json').write_text(json.dumps(videos, indent=2)+'\n')
    (args.output / 'demo_index.json').write_text(json.dumps(demos, indent=2)+'\n')
    with zipfile.ZipFile(args.output / 'backup_manifest.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json', args.backup_manifest.read_bytes())
    verified = dict(files=len(backup), bytes=sum(e['bytes'] for e in backup), verified_sha256=True,
                    storage_scope=args.storage_scope, verification_host=socket.gethostname(),
                    independent_second_copy=args.storage_scope=='two_hosts',
                    manifest_sha256=hashlib.sha256(args.backup_manifest.read_bytes()).hexdigest(),
                    steps_per_seed=config['steps'], research_training_runs=3, raw_videos=15, demos=len(demos))
    (args.output / 'backup_verified.json').write_text(json.dumps(verified, indent=2)+'\n')
    print(json.dumps(verified))


if __name__ == '__main__':
    main()
