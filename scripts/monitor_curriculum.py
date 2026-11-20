"""Read-only curriculum progress snapshot, with original versus assisted starts."""
import csv
import io
import json
from pathlib import Path
import subprocess
import time

root = Path('/home/lewis/projects/RL/rl_project')
base = root / 'outputs/curriculum'

def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None

def rows(path, skip_comment=False):
    if not path.exists():
        return []
    raw = path.read_text()
    # A writer can be in the middle of its last row during this snapshot.
    raw = raw[:raw.rfind('\n') + 1]
    if skip_comment:
        raw = raw.split('\n', 1)[1]
    return [row for row in csv.DictReader(io.StringIO(raw)) if None not in row and all(v is not None for v in row.values())]

def process(pid):
    if not pid:
        return None
    directory = Path('/proc') / str(pid)
    try:
        cmdline = directory.joinpath('cmdline').read_bytes().replace(b'\x00', b' ').decode()
        stat = directory.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'exists': True, 'state': stat[0], 'start_ticks': int(stat[19]), 'cmdline': cmdline}
    except FileNotFoundError:
        return {'pid': pid, 'exists': False}

now = time.time()
launch = read_json(base / 'launch.json')
campaign = read_json(base / 'campaign_status.json') or {}
stage = read_json(base / 'formal/status.json')
run_status = read_json(base / 'formal/runs/status.json') or {}
record = {'checked_at': now, 'next_training_check_at': now + 1800,
          'launch': launch, 'campaign': campaign, 'stage': stage, 'run_status': run_status,
          'controller_process': process(launch['pid']),
          'active_campaign_process': process(campaign.get('active_pid')),
          'seeds': []}
for seed in (701, 702, 703):
    name = f'seed{seed}'
    folder = base / 'formal/runs' / name
    progress = rows(folder / 'progress.csv')
    timed = [r for r in progress if r.get('time/total_timesteps')]
    last = timed[-1] if timed else {}
    steps = int(last.get('time/total_timesteps', 0))
    elapsed = float(last.get('time/time_elapsed', 0))
    validation = rows(folder / 'validation.csv')
    valid_groups = []
    for group in sorted({int(r['evaluation']) for r in validation}):
        episodes = [r for r in validation if int(r['evaluation']) == group]
        if len(episodes) == 10 and {int(r['initial_state_id']) for r in episodes} == set(range(30, 40)):
            valid_groups.append({'evaluation': group, 'step': int(episodes[0]['step']),
                                 'successes': sum(float(r['success']) for r in episodes),
                                 'episodes': 10})
    train = []
    for path in sorted(folder.glob('train_*.monitor.csv')):
        train.extend(rows(path, skip_comment=True))
    record['seeds'].append({'seed': seed, 'process': process(run_status.get('active', {}).get(name)),
        'steps': steps, 'fraction': steps / 1003520, 'log_elapsed_seconds': elapsed,
        'reported_fps': last.get('time/fps'),
        'remaining_training_minutes_estimate': max(0, 1003520 - steps) * elapsed / steps / 60 if steps else None,
        'latest_complete_validation': valid_groups[-1] if valid_groups else None,
        'all_complete_validations': valid_groups,
        'training_episodes': len(train),
        'training_successes': sum(r['is_success'] in ('True', '1', '1.0') for r in train),
        'latest_actual_action_noise': (rows(folder / 'action_noise.csv') or [None])[-1],
        'complete': read_json(folder / 'complete.json')})
def last_ledger_event(path):
    with path.open('rb') as stream:
        stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-8192));raw=stream.read()
    raw=raw[:raw.rfind(b'\n')+1]
    return json.loads(raw.splitlines()[-1]) if raw.splitlines() else None

for row in record['seeds']:
    folder=base/'formal/runs'/f"seed{row['seed']}"
    groups={str(prefix):{'episodes':0,'successes':0} for prefix in (0,40,100,160,200)}
    for path in sorted(folder.glob('train_*.monitor.csv')):
        for episode in rows(path,skip_comment=True):
            key=episode['curriculum_prefix_steps']
            if key not in groups:raise ValueError('Unplanned curriculum prefix in training log')
            groups[key]['episodes']+=1
            groups[key]['successes']+=int(episode['is_success'] in ('True','1','1.0'))
    events=[last_ledger_event(p) for p in sorted(folder.glob('train_*.curriculum.jsonl'))]
    events=[e for e in events if e is not None]
    row['training_success_by_prefix']=groups
    row['original_start_training']=groups['0']
    row['assisted_start_training']={key:sum(g[key] for p,g in groups.items() if p!='0') for key in ('episodes','successes')}
    row['curriculum_stage_from_logged_steps']=min(4,row['steps']*5//1003520)
    row['last_worker_ledger_events']=events
    row['recorded_teacher_steps']=sum(e['teacher_steps'] for e in events)
    row['recorded_policy_steps']=sum(e['learner_steps'] for e in events)
    row['recorded_teacher_worker_seconds']=sum(e['teacher_seconds'] for e in events)
    row['training_success_note']='Mixed initialization total; use original_start_training for unassisted episodes. Ledger counters can lag the current episode or teacher reset.'

record['gpu_snapshot'] = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,power.draw', '--format=csv'], capture_output=True, text=True).stdout.strip()
record['memory_snapshot'] = subprocess.run(['free', '-m'], capture_output=True, text=True).stdout.strip()
record['note'] = 'Read-only snapshot of training; log counters can lag active rollout or evaluation. ETA uses cumulative policy throughput; curriculum stage changes can change speed. It excludes later diagnostics and video. New artifacts have single-server integrity checks, not an independent backup. No restart action.'
output = base / 'monitoring'
output.mkdir(exist_ok=True)
raw = json.dumps(record, indent=2) + '\n'
(output / f'check_{int(now)}.json').write_text(raw)
temp = output / 'last_check.tmp'
temp.write_text(raw)
temp.replace(output / 'last_check.json')
print(raw)
