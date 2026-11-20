"""Publish the complete sparse-KL drawer campaign without restarting any phase."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import socket
import time
import zipfile

import imageio_ffmpeg
from rl_project.sparse_kl_train import validate_config

ROOT = Path(__file__).resolve().parents[1]
FORMAL_COMMIT = 'a9dc2ce3ac15866b73fb20ced75dc67b2d3246df'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_zip(path):
    with zipfile.ZipFile(path) as z:
        hashes = json.loads(z.read('sha256.json'))
        if set(z.namelist()) != set(hashes) | {'sha256.json'}:
            raise ValueError(f'Incomplete archive hash coverage: {path}')
        for name, digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f'Changed archive member: {name}')


def validate_stage(stage, campaign):
    summary = read(stage/'audit/summary.json')
    cfg = summary['config']
    validate_config(cfg)
    if (cfg['engineering_smoke'] or cfg['seeds'] != [601, 602, 603]
            or cfg['steps'] != 1003520 or cfg['horizon'] != 250
            or cfg != read(ROOT/'configs/native-5090/sparse-kl-drawer/formal.json')
            or campaign['phase'] != 'complete' or campaign['active_pid'] is not None
            or campaign['project_commit'] != FORMAL_COMMIT or len(campaign['completed']) != 6
            or any(r['exit_code'] for r in campaign['completed'])
            or campaign['summary_sha256'] != sha(stage/'audit/summary.json')
            or campaign['config_sha256'] != sha(ROOT/'configs/native-5090/sparse-kl-drawer/formal.json')
            or campaign['runner_sha256'] != sha(ROOT/'scripts/run_sparse_kl_campaign.py')):
        raise ValueError('Require the complete frozen formal campaign')
    status = read(stage/'status.json')
    if status['phase'] != 'complete' or len(status['completed']) != 8 or any(r['exit_code'] for r in status['completed']):
        raise ValueError('Formal training/evaluation/replay stages are incomplete')
    paired = read(stage/'paired_protocol.json')
    if paired['engineering_smoke'] or paired['algorithm_change'] != {'reward':['drawer_reach_pull_potential_v1','original_sparse']} or paired['secondary_algorithm_change'] != {'target_kl':[None,.02]}:
        raise ValueError('Unexpected intervention')
    controls = (ROOT/cfg['control_runs']).parent
    secondary = (ROOT/cfg['secondary_control_runs']).parent
    primary_comparison = read(stage/'comparison/comparison.json')
    secondary_comparison = read(stage/'secondary_comparison/comparison.json')
    for comparison, control in [(primary_comparison,controls),(secondary_comparison,secondary)]:
        if (comparison['treatment_summary_sha256'] != sha(stage/'audit/summary.json')
                or comparison['control_summary_sha256'] != sha(control/'audit/summary.json')
                or [r['seed'] for r in comparison['seeds']] != cfg['seeds']):
            raise ValueError('Comparison provenance differs')
    if [r['seed'] for r in summary['seeds']] != cfg['seeds']:
        raise ValueError('Missing formal seed')
    final_rows = {}
    for row in summary['seeds']:
        seed = row['seed']; run = stage/'runs'/f'seed{seed}'
        manifest = read(run/'manifest.json')
        if (manifest['project_dirty'] or manifest['project_commit'] != FORMAL_COMMIT
                or manifest['config'] != cfg or row['actual_model_steps'] != cfg['steps']
                or row['steps'] != cfg['steps'] or row['parameter_count'] != 997711
                or read(run/'complete.json')['timesteps'] != cfg['steps']):
            raise ValueError('Training source or fixed budget differs')
        for folder, records in [(stage,paired['treatment']),(controls,paired['controls']),(secondary,paired['secondary_controls'])]:
            audited = next(r for r in records if r['seed'] == seed)
            for filename,key in [('final_model.zip','model_sha256'),('final_vecnormalize.pkl','normalization_sha256')]:
                digest = sha(folder/'runs'/f'seed{seed}'/filename)
                if digest != audited[key] or (folder == stage and digest != row['checkpoint_sha256'][filename]):
                    raise ValueError('Actual checkpoint differs from model audit')
        values = list(csv.DictReader((run/'validation.csv').open()))
        last = max(int(r['evaluation']) for r in values)
        values = [r for r in values if int(r['evaluation']) == last]
        if len(values) != 10 or {int(r['initial_state_id']) for r in values} != set(cfg['eval_state_ids']):
            raise ValueError('Incomplete final validation coverage')
        final_rows[seed] = {int(r['initial_state_id']):r for r in values}
        rate = sum(float(r['success']) for r in values)/10
        a = next(r for r in primary_comparison['seeds'] if r['seed'] == seed)
        b = next(r for r in secondary_comparison['seeds'] if r['seed'] == seed)
        if rate != row['success_rate'] or rate != a['treatment']['final_success_rate'] or rate != b['treatment_final_success_rate']:
            raise ValueError('Final score differs between evidence sources')
    check_zip(stage/'audit/evidence.zip')
    check_zip(stage/'comparison/optimizer_evidence.zip')
    expected = {(s,i) for s in cfg['seeds'] for i in cfg['eval_state_ids']}
    models = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds']}
    for mode in ('deterministic','sampled'):
        folder = stage/f'diagnosis_{mode}'; data = read(folder/'summary.json')
        if (data['config'] != cfg or data['model_sha256'] != models or data['action_mode'] != mode
                or data['diagnostic_source_sha256'] != sha(ROOT/'scripts/diagnose_drawer_policy.py')
                or len(data['episodes']) != len(expected)
                or {(r['seed'],r['initial_state_id']) for r in data['episodes']} != expected):
            raise ValueError('Incomplete diagnostic coverage or provenance')
        for row in data['episodes']:
            trace = read(folder/f"seed{row['seed']}_state{row['initial_state_id']}_trajectory.json")
            if (len(trace) != row['steps'] or [r['step'] for r in trace] != list(range(1,len(trace)+1))
                    or any(r['reward'] != float(r['is_success']) or r['terminated'] != r['is_success'] for r in trace)
                    or sum(r['reward'] for r in trace) != row['native_return']
                    or trace[-1]['is_success'] != row['success']
                    or trace[-1]['goal_gap'] != row['final_goal_gap']):
                raise ValueError('Diagnostic trajectory differs from summary or native reward')
            if mode == 'deterministic':
                primary = final_rows[row['seed']][row['initial_state_id']]
                if float(primary['success']) != row['success'] or abs(float(primary['goal_gap'])-row['final_goal_gap']) > 1e-7:
                    raise ValueError('Diagnostic differs from primary final evaluation')
    return summary, final_rows


def video_inventory(stage, summary, final_rows):
    expected = {'replay'} | {f'rollouts/step{s}_{mode}' for s in (100352,501760) for mode in ('deterministic','sampled')}
    records = list(stage.rglob('replay.json'))
    if {str(p.parent.relative_to(stage)) for p in records} != expected:
        raise ValueError('Missing prespecified replay stage')
    videos = []
    for path in sorted(records):
        record = read(path)
        final_replay = path.parent == stage/'replay'
        expected_steps = 1003520 if final_replay else int(path.parent.name.split('_')[0][4:])
        expected_mode = 'deterministic' if final_replay else path.parent.name.split('_',1)[1]
        model_path = (stage/'runs/seed601/final_model.zip' if final_replay
                      else stage/'runs/seed601/checkpoints'/f'step{expected_steps}'/'latest_model.zip')
        if record['model_sha256'] != sha(model_path):
            raise ValueError('Replay does not use the retained checkpoint')
        if (record['checkpoint_steps'] != expected_steps or record['action_mode'] != expected_mode
                or record['training_fingerprint'] != summary['config']['fingerprint']
                or record['replay_fingerprint'] != summary['config']['fingerprint']):
            raise ValueError('Replay checkpoint, action mode or native runtime differs')
        if record['seed'] != 601 or [r['initial_state_id'] for r in record['episodes']] != [30,31,32]:
            raise ValueError('Replay seed or state coverage differs')
        for episode in record['episodes']:
            state = episode['initial_state_id']
            video = path.parent/f'state_{state}.mp4'
            frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
            if frames != episode['steps']+1:
                raise ValueError('Replay is incomplete')
            if path.parent == stage/'replay':
                final = final_rows[601][state]
                if (record['model_sha256'] != summary['seeds'][0]['checkpoint_sha256']['final_model.zip']
                        or float(final['success']) != episode['final']['is_success']
                        or abs(float(final['goal_gap'])-episode['final']['goal_gap']) > 1e-7):
                    raise ValueError('Final video differs from primary result')
            videos.append(dict(path=str(video),seed=601,initial_state_id=state,frames=frames,
                action_mode=record['action_mode'],checkpoint_steps=record['checkpoint_steps'],sha256=sha(video)))
    names = {'reward_state30','kl_state30','progress_state30','exploration_step100352_state30','exploration_step501760_state30'}
    if {p.stem for p in (stage/'demo').glob('*.mp4')} != names:
        raise ValueError('Missing prespecified comparison/progress/exploration demo')
    demos = []
    for video in sorted((stage/'demo').glob('*.mp4')):
        data = read(video.with_suffix('.json'))
        if (data['seed'] != 601 or data['state'] != 30 or data['task'] != 'open_drawer'
                or data['fps'] != 20 or imageio_ffmpeg.count_frames_and_secs(str(video))[0] != data['frames']
                or len({r['initial_sha256'] for r in data['sources']}) != 1):
            raise ValueError('Demo coverage/timing mismatch')
        for source in data['sources']:
            raw = ROOT/source['video']; replay = read(raw.parent/'replay.json')
            episode = next(r for r in replay['episodes'] if r['initial_state_id'] == 30)
            if (source['initial_sha256'] != sha(raw.parent/'state_30_initial.png')
                    or source['model_sha256'] != replay['model_sha256']
                    or source['steps'] != episode['steps'] or source['native_success'] != episode['final']['is_success']):
                raise ValueError('Demo source changed')
        if video.stem.startswith('exploration') and len({r['model_sha256'] for r in data['sources']}) != 1:
            raise ValueError('Exploration pair must use the same model')
        demos.append(dict(data,path=str(video),sha256=sha(video)))
    if len(videos) != 15 or {str(p) for p in stage.rglob('*.mp4')} != {r['path'] for r in videos+demos}:
        raise ValueError('Unexpected video inventory')
    return videos, demos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'doc/results/sparse_kl_drawer/final')
    args = parser.parse_args()
    base = ROOT/'outputs/sparse_kl_drawer'; stage = base/'formal'
    if args.output.exists(): raise FileExistsError(args.output)
    campaign = read(base/'campaign_status.json')
    summary, final_rows = validate_stage(stage,campaign)
    videos, demos = video_inventory(stage,summary,final_rows)
    files = {str(p.relative_to(stage)):dict(bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(stage.rglob('*')) if p.is_file()}
    staging = args.output.with_name(f'.final-staging-{time.time_ns()}')
    staging.mkdir(parents=True,exist_ok=False)
    for folder in ('audit','comparison','secondary_comparison'):
        shutil.copytree(stage/folder,staging/folder)
    for name in ('status.json','paired_protocol.json'):
        shutil.copy2(stage/name,staging/name)
    shutil.copy2(base/'campaign_status.json',staging/'campaign_status.json')
    for mode in ('deterministic','sampled'):
        source = stage/f'diagnosis_{mode}'
        shutil.copy2(source/'summary.json',staging/f'diagnosis_{mode}.json')
        with zipfile.ZipFile(staging/f'diagnosis_{mode}_trajectories.zip','x',zipfile.ZIP_DEFLATED) as z:
            hashes = {}
            for p in sorted(source.glob('*_trajectory.json')):
                z.writestr(p.name,p.read_bytes());hashes[p.name]=sha(p)
            if len(hashes) != 30:raise ValueError('Missing diagnostic trajectory')
            z.writestr('sha256.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(staging/'replay_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for p in sorted(stage.rglob('*.json')):
            rel = p.relative_to(stage)
            if rel.parts[0] not in ('replay','rollouts','demo'):continue
            z.writestr(str(rel),p.read_bytes());hashes[str(rel)]=sha(p)
        z.writestr('sha256.json',json.dumps(hashes,indent=2))
    (staging/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
    (staging/'demo_index.json').write_text(json.dumps(demos,indent=2)+'\n')
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(dict(files=files),indent=2))
    for name,row in files.items():
        if (stage/name).stat().st_size != row['bytes'] or sha(stage/name) != row['sha256']:
            raise ValueError('Source changed during finalization')
    verified = dict(files=len(files),bytes=sum(r['bytes'] for r in files.values()),verified_sha256=True,
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        steps_per_seed=1003520,research_training_runs=3,raw_videos=15,demos=5,
        finalizer_sha256=sha(Path(__file__)),verified_at=time.time())
    (staging/'backup_verified.json').write_text(json.dumps(verified,indent=2)+'\n')
    hashes = {str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()}
    (staging/'archive_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    if args.output.exists():raise FileExistsError(args.output)
    staging.rename(args.output)
    print(json.dumps(dict(output=str(args.output),**verified)))


if __name__ == '__main__':main()
