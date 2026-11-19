"""Archive audited native results and derive per-run diagnostics for the report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

from rl_project.paths import ROOT
from optimizer_logs import read_updates


def rows(path):
    """Read a normal CSV, excluding the optional Monitor metadata line."""
    with path.open() as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith('#')))


def main():
    """Require the complete frozen campaign, then export small evidence and plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan_path = ROOT / 'configs/native-5090/rebaseline.json'
    plan = json.loads(plan_path.read_text())
    digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    status = json.loads((args.runs / 'status.json').read_text())
    if (status['phase'] != 'complete' or status['active'] or status['errors']
            or status['plan_sha256'] != digest
            or set(status['completed']) != {s['name'] for s in plan['stages']}):
        raise ValueError('Campaign has not fully completed its frozen plan')
    records, video_records = [], []
    for stage in plan['stages']:
        folder = args.runs / stage['name']
        runs = [folder / 'runs'] if stage['kind'] == 'pilot' else sorted(p.parent for p in folder.glob('runs/*/manifest.json'))
        if len(runs) != stage['training_runs']:
            raise ValueError('Missing independent training runs')
        for run in runs:
            m = json.loads((run / 'manifest.json').read_text())
            if m['project_dirty'] or json.loads((run / 'complete.json').read_text())['timesteps'] != stage['steps']:
                raise ValueError('Dirty source or incomplete budget')
            if 'config' in stage:
                expected_config = json.loads((ROOT / stage['config']).read_text())
                if m.get('study', m.get('config')) != expected_config:
                    raise ValueError('Run differs from native frozen configuration')
            actual_runtime = m.get('fingerprint', m)
            if any(actual_runtime[k] != v for k, v in plan['runtime'].items()):
                raise ValueError('Run was not produced by the native runtime')
            evaluation = rows(run / ('test.csv' if stage['kind'] == 'study' else 'validation.csv'))
            final_id = max(int(x['evaluation']) for x in evaluation)
            final = [x for x in evaluation if int(x['evaluation']) == final_id]
            states = list(range(40, 50)) if stage['kind'] == 'study' else list(range(30, 40))
            if sorted(int(x['initial_state_id']) for x in final) != states or any(int(x['step']) != stage['steps'] for x in final):
                raise ValueError('Incomplete final evaluation coverage')
            training = [row for p in sorted(run.glob('train_*.monitor.csv')) for row in rows(p)]
            updates = [x for x in rows(run / 'progress.csv') if x.get('train/approx_kl')]
            last = updates[-1] if updates else {}
            tail = updates[-100:]
            def value(key):
                return float(last[key]) if last.get(key) else None
            record = dict(stage=stage['name'], run=str(run.relative_to(args.runs)),
                seed=m.get('seed', m.get('args', {}).get('seed')), steps=stage['steps'],
                final_success_rate=statistics.mean(float(x['success']) for x in final),
                evaluation_split='test' if stage['kind'] == 'study' else 'validation',
                training_episodes=len(training), training_successes=sum(x['is_success'] == 'True' for x in training),
                last_approx_kl=value('train/approx_kl'), last_clip_fraction=value('train/clip_fraction'),
                last_action_std=value('train/std'), last_explained_variance=value('train/explained_variance'),
                median_last_100_approx_kl=statistics.median(float(x['train/approx_kl']) for x in tail) if tail else None,
                project_commit=m['project_commit'], project_dirty=m['project_dirty'],
                checkpoint_sha256={name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                    for name in ('final_model.zip', 'final_vecnormalize.pkl')})
            records.append(record)
        for video in sorted(folder.rglob('*.mp4')):
            video_records.append(dict(path=str(video.relative_to(args.runs)), bytes=video.stat().st_size,
                                      sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
    if len(records) != plan['total_training_runs'] or sum(r['steps'] for r in records) != plan['total_training_transitions']:
        raise ValueError('Campaign totals differ from the frozen inventory')
    args.output.mkdir(parents=True, exist_ok=False)
    for stage in plan['stages']:
        folder = args.runs / stage['name']
        shutil.copytree(folder / 'audit', args.output / stage['name'] / 'audit')
    shutil.copytree(args.runs / 'comparisons', args.output / 'comparisons')
    for name in ('status.json', 'handoff.json', 'handoff_complete.json', 'pool_handoff.json', 'pool_handoff_complete.json'):
        shutil.copy2(args.runs / name, args.output / name)
    shutil.copy2(plan_path, args.output / 'plan.json')
    # Representative stills are from fixed final first-seed replays, not selected outcomes.
    stills = args.output / 'stills'
    stills.mkdir()
    for stage in plan['stages']:
        folder = args.runs / stage['name']
        for image in sorted((folder / 'replay').rglob('state_30_*.png')):
            relative = image.relative_to(folder / 'replay')
            target = stills / stage['name'] / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target)
    result = dict(training_runs=len(records), training_steps=sum(r['steps'] for r in records),
        video_count=len(video_records), plan_sha256=digest, seeds=records,
        scope='Native 5090 training only; no historical scores or engineering probes included')
    (args.output / 'campaign_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'video_inventory.json').write_text(json.dumps(video_records, indent=2) + '\n')
    with (args.output / 'per_run.csv').open('w', newline='') as stream:
        fields = [key for key in records[0] if key != 'checkpoint_sha256']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: v for k, v in r.items() if k in fields} for r in records)
    plot_diagnostics(args.runs, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'seeds'}, indent=2))


def plot_diagnostics(runs, output):
    """Plot all drawer seeds; show low entropy and large policy updates without causal claims."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = [('drawer_open_state_long', 'State / sparse'), ('drawer_open_state_shaped', 'State / shaped'),
              ('drawer_open_visual_sparse', 'RGB / sparse'), ('drawer_open_visual_shaped', 'RGB / shaped')]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True)
    for col, (stage, label) in enumerate(groups):
        for p in sorted((runs / stage / 'runs').glob('seed*/progress.csv')):
            completed = json.loads((p.parent / 'complete.json').read_text())['timesteps']
            data = read_updates(p, completed)
            steps = [x['optimizer_environment_steps'] for x in data]
            for row, key in enumerate(('train/approx_kl', 'train/clip_fraction', 'train/std')):
                axes[row, col].plot(steps, [float(x[key]) for x in data], label=p.parent.name, linewidth=.8, alpha=.8)
        axes[0, col].set_title(label)
        axes[0, col].set_yscale('log')
        axes[1, col].set_ylim(0, 1)
        axes[2, col].set_xlabel('Training transitions')
        for row in range(3):
            axes[row, col].grid(alpha=.2)
        axes[2, col].legend(fontsize=7)
    for row, label in enumerate(('Approximate KL (log scale)', 'Clip fraction', 'Mean action std')):
        axes[row, 0].set_ylabel(label)
    fig.suptitle('Native 5090 drawer experiments: PPO update diagnostics (all seeds)')
    fig.tight_layout()
    fig.savefig(output / 'drawer_update_diagnostics.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
