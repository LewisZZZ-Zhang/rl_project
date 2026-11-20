"""Archive completed formal BC/PPO evidence; never train or resume a phase."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import socket
import statistics
import time
import zipfile

import imageio_ffmpeg
from rl_project.bc_train import validate_config
from rl_project.bc_audit import audit_bc_run
from rl_project.paths import ROOT

FORMAL_COMMIT = '6c1ea645eaa8cd73b11d73f45f8f79b2be626fc7'
CONFIG = ROOT/'configs/native-5090/bc-initialization/formal.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def completed(status, count):
    require(status['phase'] == 'complete' and len(status['completed']) == count
            and all(r['exit_code'] == 0 for r in status['completed']), 'Incomplete stage ledger')


def validation(path, step, states):
    rows = list(csv.DictReader(path.open()))
    last = max(int(r['evaluation']) for r in rows)
    rows = [r for r in rows if int(r['evaluation']) == last]
    require(len(rows) == len(states) and {int(r['initial_state_id']) for r in rows} == set(states)
            and all(int(r['step']) == step and float(r['success']) in (0, 1)
                    and float(r['return']) == float(r['success']) for r in rows), 'Incomplete native evaluation')
    return {int(r['initial_state_id']): r for r in rows}


def check_zip(path):
    with zipfile.ZipFile(path) as archive:
        hashes = json.loads(archive.read('sha256.json'))
        require(len(archive.namelist()) == len(hashes)+1 and set(archive.namelist()) == set(hashes)|{'sha256.json'},
                'Missing archive hash coverage')
        for name, digest in hashes.items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, 'Changed archive member: '+name)


def check_diagnosis(folder, cfg, kind, mode, models, primary):
    data = read(folder/'summary.json')
    expected = {(s, i) for s in cfg['seeds'] for i in cfg['eval_state_ids']}
    source = 'replay_bc_initialization.py' if kind == 'bc' else 'diagnose_bowl_policy.py'
    require(data['config'] == cfg and data['model_sha256'] == models and data['action_mode'] == mode
            and data['action_seed_base'] == (20261119 if mode == 'sampled' else None)
            and data['diagnostic_source_sha256'] == sha(ROOT/'scripts'/source)
            and len(data['episodes']) == len(expected)
            and {(r['seed'], r['initial_state_id']) for r in data['episodes']} == expected,
            'Incomplete diagnostic coverage or changed source/model')
    if kind == 'bc':
        require(data['checkpoint_kind'] == 'bc' and data['ppo_transitions'] == 0, 'Not a BC-only diagnostic')
    for row in data['episodes']:
        trace = read(folder/f"seed{row['seed']}_state{row['initial_state_id']}_trajectory.json")['trajectory']
        require(len(trace) == row['steps'] and 1 <= len(trace) <= cfg['horizon']
                and [r['step'] for r in trace] == list(range(1, len(trace)+1)), 'Incomplete trajectory')
        final = trace[-1]
        require(final['is_success'] == row['success'] and row['native_return'] == float(row['success'])
                and not any(r['is_success'] for r in trace[:-1])
                and (row['success'] or len(trace) == cfg['horizon'])
                and row['ever_grasp_contact'] == any(r['grasp_contact'] for r in trace)
                and row['max_bowl_lift'] == max(r['bowl_lift'] for r in trace), 'Diagnostic summary differs from trace')
        if kind == 'bc':
            require(all(r['reward'] == float(r['is_success']) and r['terminated'] == bool(r['is_success']) for r in trace)
                    and row['native_return'] == sum(r['reward'] for r in trace)
                    and row['final_goal_gap'] == final['goal_gap'], 'BC native reward or gap differs')
        else:
            require(row['grasp_contact_steps'] == sum(r['grasp_contact'] for r in trace)
                    and row['min_eef_bowl_distance'] == min(r['eef_bowl_distance'] for r in trace)
                    and row['min_bowl_target_distance'] == min(r['bowl_target_distance'] for r in trace)
                    and row['final_bowl_target_distance'] == final['bowl_target_distance'], 'PPO diagnostic aggregates differ')
        if mode == 'deterministic':
            original = primary[row['seed']][row['initial_state_id']]
            require(float(original['success']) == row['success']
                    and abs(float(original['goal_gap'])-final['goal_gap']) <= 1e-7, 'Reload differs from primary validation')
    return data


def validate_stage(stage, campaign):
    # Reject an active job before reading any partial training outputs.
    completed(campaign, 8)
    require(campaign['active_pid'] is None and campaign['project_commit'] == FORMAL_COMMIT
            and campaign['runner_sha256'] == sha(ROOT/'scripts/run_bc_campaign.py')
            and campaign['config_sha256'] == sha(CONFIG), 'Campaign provenance differs')
    completed(read(stage/'status.json'), 8)
    summary = read(stage/'audit/summary.json'); cfg = summary['config']; validate_config(cfg)
    require(not cfg['engineering_smoke'] and cfg == read(CONFIG) and cfg['seeds'] == [701,702,703]
            and cfg['steps'] == 1003520 and cfg['horizon'] == 250
            and campaign['summary_sha256'] == sha(stage/'audit/summary.json')
            and campaign['engineering_verification_sha256'] == sha(ROOT/'doc/results/bc_initialization/libero_preflight/verification.json')
            and [r['seed'] for r in summary['seeds']] == cfg['seeds'], 'Not the complete formal BC group')
    paired = read(stage/'paired_protocol.json'); control = (ROOT/cfg['control_runs']).parent
    require(not paired['engineering_smoke'] and paired['algorithm_change'] ==
            {'policy_initialization':['random','supervised_gaussian_actor_initialization']}, 'Unexpected intervention')
    comparisons = {name: read(stage/name/'comparison.json') for name in ('comparison','bc_comparison')}
    for comparison in comparisons.values():
        require(comparison['treatment_summary_sha256'] == sha(stage/'audit/summary.json')
                and comparison['control_summary_sha256'] == sha(control/'audit/summary.json')
                and [r['seed'] for r in comparison['seeds']] == cfg['seeds'], 'Unpaired comparison source')
    primary = {'bc':{}, 'ppo':{}}; models = {'bc':{}, 'ppo':{}}
    expected_pairs = {}
    for row in summary['seeds']:
        seed = row['seed']; run = stage/'runs'/f'seed{seed}'
        manifest = read(run/'manifest.json')
        require(not manifest['project_dirty'] and manifest['project_commit'] == FORMAL_COMMIT
                and manifest['config'] == cfg and row['actual_model_steps'] == cfg['steps']
                and row['steps'] == cfg['steps'] and row['parameter_count'] == 997711
                and read(run/'complete.json')['timesteps'] == cfg['steps'], 'Changed training source/budget')
        actual = audit_bc_run(run,cfg,seed)
        audit = next(r for r in paired['treatment'] if r['seed'] == seed)
        require(actual == row['bc_initialization'] == audit['bc_initialization'], 'Actual BC/PPO accounting differs')
        for name,key in [('final_model.zip','model_sha256'),('final_vecnormalize.pkl','normalization_sha256')]:
            require(sha(run/name) == row['checkpoint_sha256'][name] == audit[key], 'Changed final checkpoint')
            old = next(r for r in paired['controls'] if r['seed'] == seed)
            require(sha(control/'runs'/f'seed{seed}'/name) == old[key], 'Changed control checkpoint')
        models['bc'][str(seed)] = actual['bc_model_sha256']; models['ppo'][str(seed)] = audit['model_sha256']
        primary['bc'][seed] = validation(run/'bc_validation.csv',0,cfg['eval_state_ids'])
        primary['ppo'][seed] = validation(run/'validation.csv',cfg['steps'],cfg['eval_state_ids'])
        scratch = validation(control/'runs'/f'seed{seed}'/'validation.csv',cfg['steps'],cfg['eval_state_ids'])
        scores = [statistics.mean(float(r['success']) for r in values.values())
                  for values in (scratch,primary['bc'][seed],primary['ppo'][seed])]
        triple = next(r for r in comparisons['bc_comparison']['seeds'] if r['seed'] == seed)
        pair = next(r for r in comparisons['comparison']['seeds'] if r['seed'] == seed)
        require(scores == [triple[k] for k in ('from_scratch_ppo','bc_only','bc_then_ppo')]
                and scores[0] == pair['control']['final_success_rate']
                and scores[1] == actual['bc_success_rate'] and scores[2] == row['success_rate'] == pair['treatment']['final_success_rate']
                and triple['ppo_after_bc_difference_pp'] == 100*(scores[2]-scores[1])
                and triple['initialized_vs_scratch_difference_pp'] == 100*(scores[2]-scores[0])
                and triple['supervised_gradient_steps'] == 10000 and triple['ppo_transitions'] == cfg['steps']
                and triple['bc_seconds'] == actual['bc_seconds'], 'Mismatched paired scores/costs')
        for state in cfg['eval_state_ids']:
            expected_pairs[(seed,state)] = [float(d[state]['success']) for d in (scratch,primary['bc'][seed],primary['ppo'][seed])]
        episodes = []
        for path in run.glob('train_*.monitor.csv'):
            with path.open() as stream: episodes.extend(csv.DictReader(line for line in stream if not line.startswith('#')))
        require(len(episodes) == row['training_episodes']
                and sum(r['is_success'] == 'True' for r in episodes) == row['training_successes'], 'Native training counts differ')
    values = list(csv.DictReader((stage/'bc_comparison/paired.csv').open()))
    require(len(values) == 30 and {(int(r['seed']),int(r['initial_state_id'])) for r in values} == set(expected_pairs), 'Missing paired CSV episode')
    for r in values:
        require([float(r[k]) for k in ('from_scratch_ppo','bc_only','bc_then_ppo')] == expected_pairs[(int(r['seed']),int(r['initial_state_id']))], 'Paired CSV scores differ')
    triple = comparisons['bc_comparison']
    for aggregate,field in [('mean_bc_only_success_rate','bc_only'),('mean_bc_then_ppo_success_rate','bc_then_ppo'),
                            ('mean_ppo_after_bc_difference_pp','ppo_after_bc_difference_pp'),('mean_initialized_vs_scratch_difference_pp','initialized_vs_scratch_difference_pp')]:
        require(triple[aggregate] == statistics.mean(r[field] for r in triple['seeds']), 'Incorrect comparison mean')
    require(triple['shared_demonstration_transitions'] == 6369 and triple['teacher_collection_physical_steps'] == 13238
            and triple['dataset_summary_sha256'] == cfg['bc_initialization']['dataset_summary_sha256'], 'Teacher cost/source mismatch')
    scores = [r['success_rate'] for r in summary['seeds']]
    require(summary['mean_success_rate'] == statistics.mean(scores)
            and summary['sample_std_success_rate'] == statistics.stdev(scores)
            and summary['stable_pass'] == (statistics.mean(scores) >= .8 and min(scores) >= .6)
            and campaign['bc_mean_success_rate'] == triple['mean_bc_only_success_rate'], 'Wrong aggregate decision')
    check_zip(stage/'audit/evidence.zip'); check_zip(stage/'comparison/optimizer_evidence.zip')
    diagnostics = {}
    for kind in ('bc','ppo'):
        for mode in ('deterministic','sampled'):
            name = f'bc_{mode}' if kind == 'bc' else f'diagnosis_{mode}'
            diagnostics[name] = check_diagnosis(stage/name,cfg,kind,mode,models[kind],primary[kind])
    return summary,primary,diagnostics


def video_inventory(stage, summary, primary):
    cfg = summary['config']; seed = cfg['seeds'][0]; run = stage/'runs'/f'seed{seed}'
    specs = {'replay':('final',cfg['steps'],'deterministic',run/'final_model.zip')}
    for mode in ('deterministic','sampled'):
        specs[f'bc_{mode}/replay'] = ('bc',0,mode,run/'bc_model.zip')
        for step in cfg['retained_steps']:
            specs[f'rollouts/step{step}_{mode}'] = ('latest',step,mode,run/'checkpoints'/f'step{step}'/'latest_model.zip')
    records = list(stage.rglob('replay.json'))
    require({str(p.parent.relative_to(stage)) for p in records} == set(specs), 'Missing prespecified replay group')
    videos = []
    for path in sorted(records):
        data = read(path); kind,step,mode,model = specs[str(path.parent.relative_to(stage))]
        require(data['seed'] == seed and [r['initial_state_id'] for r in data['episodes']] == [30,31,32]
                and data['checkpoint_kind'] == kind and data['checkpoint_steps'] == step and data['action_mode'] == mode
                and data['model_sha256'] == sha(model) and data['training_fingerprint'] == cfg['fingerprint']
                and data['replay_fingerprint'] == cfg['fingerprint'], 'Replay identity/provenance differs')
        for episode in data['episodes']:
            state = episode['initial_state_id']; video = path.parent/f'state_{state}.mp4'
            frames,_ = imageio_ffmpeg.count_frames_and_secs(str(video))
            require(frames == episode['steps']+1 and episode['return'] == float(episode['final']['is_success']), 'Incomplete/native-invalid replay')
            if kind in ('bc','final') and mode == 'deterministic':
                original = primary['bc' if kind == 'bc' else 'ppo'][seed][state]
                require(float(original['success']) == episode['final']['is_success']
                        and abs(float(original['goal_gap'])-episode['final']['goal_gap']) <= 1e-7, 'Video differs from primary score')
            videos.append(dict(path=str(video),seed=seed,initial_state_id=state,frames=frames,sha256=sha(video),
                               checkpoint_kind=kind,checkpoint_steps=step,action_mode=mode,model_sha256=data['model_sha256']))
    bc = stage/'bc_deterministic/replay'; final = stage/'replay'
    expected = {
        'scratch_vs_bc_ppo_state30':[(ROOT/cfg['control_runs']).parent/'replay',final],
        'bc_vs_bc_ppo_state30':[bc,final],
        'progress_state30':[bc]+[stage/'rollouts'/f'step{s}_deterministic' for s in cfg['retained_steps']]+[final],
        'exploration_bc_state30':[bc,stage/'bc_sampled/replay'],
        **{f'exploration_step{s}_state30':[stage/'rollouts'/f'step{s}_{m}' for m in ('deterministic','sampled')] for s in cfg['retained_steps']}}
    require({p.stem for p in (stage/'demo').glob('*.mp4')} == set(expected), 'Missing prespecified demo')
    demos = []
    for video in sorted((stage/'demo').glob('*.mp4')):
        data = read(video.with_suffix('.json')); frames,_ = imageio_ffmpeg.count_frames_and_secs(str(video))
        require(data['seed'] == seed and data['state'] == 30 and data['task'] == 'place_bowl'
                and data['fps'] == 20 and data['frames'] == frames
                and len({r['initial_sha256'] for r in data['sources']}) == 1
                and [(ROOT/r['video']).resolve() for r in data['sources']] == [(p/'state_30.mp4').resolve() for p in expected[video.stem]], 'Demo identity/source order differs')
        for source in data['sources']:
            raw = ROOT/source['video']; replay = read(raw.parent/'replay.json')
            episode = next(r for r in replay['episodes'] if r['initial_state_id'] == 30)
            require(source['model_sha256'] == replay['model_sha256'] and source['initial_sha256'] == sha(raw.parent/'state_30_initial.png')
                    and source['steps'] == episode['steps'] and source['native_success'] == episode['final']['is_success'], 'Demo source changed')
        require(frames == max(s['steps'] for s in data['sources'])+1, 'Demo incomplete')
        demos.append(dict(data,path=str(video),sha256=sha(video)))
    require(len(videos) == 21 and len(demos) == 6 and {str(p) for p in stage.rglob('*.mp4')} == {r['path'] for r in videos+demos}, 'Unexpected video inventory')
    return videos,demos


def write_zip(destination, paths):
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
        hashes = {}
        for name,path in sorted(paths.items()):
            archive.writestr(name,path.read_bytes()); hashes[name] = sha(path)
        archive.writestr('sha256.json',json.dumps(hashes,indent=2))
    check_zip(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'doc/results/bc_initialization/final')
    args = parser.parse_args(); base = ROOT/'outputs/bc_initialization'; stage = base/'formal'
    if args.output.exists(): raise FileExistsError(args.output)
    summary,primary,diagnostics = validate_stage(stage,read(base/'campaign_status.json'))
    videos,demos = video_inventory(stage,summary,primary)
    files = {str(p.relative_to(stage)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(stage.rglob('*')) if p.is_file()}
    staging = args.output.with_name(f'.final-staging-{time.time_ns()}'); staging.mkdir(parents=True,exist_ok=False)
    for name in ('audit','comparison','bc_comparison'): shutil.copytree(stage/name,staging/name)
    for name in ('status.json','paired_protocol.json'): shutil.copy2(stage/name,staging/name)
    shutil.copy2(base/'campaign_status.json',staging/'campaign_status.json')
    for name in diagnostics:
        shutil.copy2(stage/name/'summary.json',staging/f'{name}.json')
        traces = {p.name:p for p in (stage/name).glob('*_trajectory.json')}
        require(len(traces) == 30,'Missing diagnostic trace'); write_zip(staging/f'{name}_trajectories.zip',traces)
    for seed in summary['config']['seeds']:
        folder = staging/f'seed{seed}'; folder.mkdir()
        for name in ('manifest.json','optimizer_steps.json','bc_initialization.json','bc_validation.csv','bc_metrics.jsonl','progress.csv'):
            shutil.copy2(stage/'runs'/f'seed{seed}'/name,folder/name)
    prefixes = ('replay','rollouts','demo','bc_deterministic','bc_sampled')
    write_zip(staging/'replay_evidence.zip',{str(p.relative_to(stage)):p for p in stage.rglob('*.json')
              if p.relative_to(stage).parts[0] in prefixes and ('replay' in p.relative_to(stage).parts or p.relative_to(stage).parts[0] in ('rollouts','demo'))})
    (staging/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
    (staging/'demo_index.json').write_text(json.dumps(demos,indent=2)+'\n')
    with zipfile.ZipFile(staging/'backup_manifest.zip','x',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('manifest.json',json.dumps(dict(files=files),indent=2))
    for name,row in files.items():
        require((stage/name).stat().st_size == row['bytes'] and sha(stage/name) == row['sha256'], 'Source changed during archive')
    result = dict(files=len(files),bytes=sum(r['bytes'] for r in files.values()),verified_sha256=True,
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        research_training_runs=3,steps_per_seed=1003520,supervised_initialization_phases=3,supervised_updates_per_seed=10000,
        shared_demonstration_transitions=6369,teacher_collection_physical_steps=13238,
        raw_videos=21,demos=6,finalizer_sha256=sha(Path(__file__)),verified_at=time.time())
    (staging/'backup_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},indent=2)+'\n')
    if args.output.exists(): raise FileExistsError(args.output)
    staging.rename(args.output); print(json.dumps(dict(output=str(args.output),**result)))


if __name__ == '__main__':main()
