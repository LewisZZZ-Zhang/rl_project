"""Compare complete frozen bowl replays using native success and geometric diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(folder):
    """Validate diagnostic episode coverage and trajectories, then return contact, lift, and target-height counts."""
    source = folder / 'summary.json'
    data = json.loads(source.read_text())
    config = data['config']
    expected = {(seed, state) for seed in config['seeds'] for state in config['eval_state_ids']}
    seen = [(e['seed'], e['initial_state_id']) for e in data['episodes']]
    if set(seen) != expected or len(seen) != len(expected):
        raise ValueError('Missing or duplicate diagnostic episodes')
    records, hashes = [], {'summary.json': hashlib.sha256(source.read_bytes()).hexdigest()}
    for episode in data['episodes']:
        name = f"seed{episode['seed']}_state{episode['initial_state_id']}_trajectory.json"
        raw = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        trajectory = json.loads(raw)['trajectory']
        if len(trajectory) != episode['steps'] or [r['step'] for r in trajectory] != list(range(1, len(trajectory)+1)):
            raise ValueError('Diagnostic trajectory steps differ from summary')
        if (trajectory[-1]['is_success'] != episode['success']
                or episode['native_return'] != float(episode['success'])
                or sum(r['grasp_contact'] for r in trajectory) != episode['grasp_contact_steps']
                or max(r['bowl_lift'] for r in trajectory) != episode['max_bowl_lift']):
            raise ValueError('Diagnostic trajectory and summary disagree')
        streak = longest = 0
        for row in trajectory:
            streak = streak+1 if row['grasp_contact'] else 0
            longest = max(longest, streak)
        height = [r['bowl_xyz'][2]-r['target_xyz'][2] for r in trajectory]
        records.append(dict(seed=episode['seed'], initial_state_id=episode['initial_state_id'],
            success=episode['success'], ever_grasp=episode['ever_grasp_contact'],
            lift_above_2cm=episode['max_bowl_lift']>.02, max_contact_streak=longest,
            max_height_minus_target=max(height), ever_target_height=max(height)>=0,
            contact_at_target_height=any(r['grasp_contact'] and h>=0 for r,h in zip(trajectory,height))))
    def counts(rows):
        """Count successes and each recorded contact or height event across the selected episode records."""
        return dict(episodes=len(rows), **{key:sum(r[key] for r in rows) for key in
            ('success', 'ever_grasp', 'lift_above_2cm', 'ever_target_height', 'contact_at_target_height')})
    return dict(action_mode=data['action_mode'], action_seed_base=data['action_seed_base'],
                model_sha256=data['model_sha256'], totals=counts(records),
                per_seed={str(seed):counts([r for r in records if r['seed']==seed]) for seed in config['seeds']},
                episodes=records, source_sha256=hashes)


def main():
    """Compare matched control/treatment replay coverage and write descriptive behavior totals for both action modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for group, directory in [('control',args.control),('treatment',args.treatment)]:
        for mode in ('deterministic','sampled'):
            result[f'{group}_{mode}'] = summarize(directory / f'diagnosis_{mode}')
    for mode in ('deterministic','sampled'):
        a,b = result[f'control_{mode}'],result[f'treatment_{mode}']
        if ([(r['seed'],r['initial_state_id']) for r in a['episodes']] !=
                [(r['seed'],r['initial_state_id']) for r in b['episodes']]
                or a['action_mode'] != b['action_mode'] or a['action_seed_base'] != b['action_seed_base']):
            raise ValueError('Unmatched replay coverage or action RNG')
    result['note'] = ('Target center height is a diagnostic reference, not the native In predicate. '
                      'Two-finger contact does not prove secure grasp; sampled replays are post-training diagnostics, not training trajectories.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['totals'] for k,v in result.items() if isinstance(v,dict)},indent=2))


if __name__ == '__main__':
    main()
