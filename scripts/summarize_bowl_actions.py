"""Describe command continuity in completed paired replays, without a causal claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def summarize(stage, mode):
    """Validate final replay coverage and summarize command continuity, saturation, gripper sign changes, and contact streaks."""
    folder = stage / f'diagnosis_{mode}'
    source = folder / 'summary.json'
    data = json.loads(source.read_text())
    final = json.loads((stage / 'audit/summary.json').read_text())
    expected = {(seed, state) for seed in final['config']['seeds']
                for state in final['config']['eval_state_ids']}
    observed = [(r['seed'], r['initial_state_id']) for r in data['episodes']]
    models = {str(r['seed']): r['checkpoint_sha256']['final_model.zip'] for r in final['seeds']}
    if (set(observed) != expected or len(observed) != len(expected)
            or data['model_sha256'] != models or data['action_mode'] != mode):
        raise ValueError('Replay coverage or model provenance mismatch')
    records = []
    for episode in data['episodes']:
        path = folder / f"seed{episode['seed']}_state{episode['initial_state_id']}_trajectory.json"
        raw = path.read_bytes()
        trajectory = json.loads(raw)['trajectory']
        if (len(trajectory) != episode['steps'] or len(trajectory) < 2
                or [r['step'] for r in trajectory] != list(range(1, len(trajectory)+1))
                or trajectory[-1]['is_success'] != episode['success']
                or sum(r['grasp_contact'] for r in trajectory) != episode['grasp_contact_steps']):
            raise ValueError('Trajectory differs from completed diagnostic')
        actions = [r['action'] for r in trajectory]
        if any(len(a) != 7 or any(not math.isfinite(v) or abs(v) > 1 for v in a) for a in actions):
            raise ValueError('Expected seven finite clipped normalized commands')
        longest = streak = 0
        for row in trajectory:
            streak = streak + 1 if row['grasp_contact'] else 0
            longest = max(streak, longest)
        records.append(dict(seed=episode['seed'], initial_state_id=episode['initial_state_id'],
            steps=len(trajectory), success=episode['success'], max_contact_streak_steps=longest,
            mean_arm_action_delta_l1_per_axis=statistics.mean(
                sum(abs(b[k]-a[k]) for k in range(6))/6 for a,b in zip(actions,actions[1:])),
            gripper_sign_flip_fraction=sum(a[6]*b[6]<0 for a,b in zip(actions,actions[1:]))/(len(actions)-1),
            action_saturation_fraction=sum(abs(v)>=.999999 for a in actions for v in a)/(len(actions)*7),
            source_sha256=hashlib.sha256(raw).hexdigest()))
    metrics = ('max_contact_streak_steps', 'mean_arm_action_delta_l1_per_axis',
               'gripper_sign_flip_fraction', 'action_saturation_fraction')
    return dict(summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), model_sha256=models,
        episodes=records, mean_over_episodes={k:statistics.mean(r[k] for r in records) for k in metrics},
        median_over_episodes={k:statistics.median(r[k] for r in records) for k in metrics})


def main():
    """Write paired control/treatment action diagnostics while disclosing that command changes are not physical jerk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {f'{name}_{mode}': summarize(stage, mode)
              for name,stage in [('control',args.control),('treatment',args.treatment)]
              for mode in ('deterministic','sampled')}
    result['note'] = ('Post-training diagnostics, not training trajectories or causal evidence. '
        'Action deltas are normalized clipped command changes, not physical jerk. '
        'Gripper sign changes ignore pairs containing exactly zero; contact is not secure grasp. '
        'Episode means include episodes without contact. Sampling modes follow different physical trajectories.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v['mean_over_episodes'] for k,v in result.items() if isinstance(v,dict)},indent=2))


if __name__ == '__main__':
    main()
