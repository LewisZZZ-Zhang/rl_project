"""Post-hoc drawer motion in archived final-model bowl trajectories; no simulator use."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def summarize(base, mode):
    """Validate archived final-policy trajectories and summarize incidental drawer motion and target displacement."""
    summary_path = base/f'diagnosis_{mode}.json'
    raw = summary_path.read_bytes()
    data = json.loads(raw)
    group = json.loads((base/'audit/summary.json').read_text())
    expected = {(seed,state) for seed in group['config']['seeds'] for state in group['config']['eval_state_ids']}
    identities = [(r['seed'],r['initial_state_id']) for r in data['episodes']]
    models = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in group['seeds']}
    if (data['model_sha256']!=models or data['config']!=group['config'] or data['action_mode']!=mode
            or set(identities)!=expected or len(identities)!=len(expected)):
        raise ValueError('Wrong final model, protocol or incomplete diagnostic coverage')
    rows=[]
    archive_path=base/f'diagnosis_{mode}_trajectories.zip'
    with zipfile.ZipFile(archive_path) as archive:
        for episode in data['episodes']:
            name=f"seed{episode['seed']}_state{episode['initial_state_id']}_trajectory.json"
            trajectory_raw=archive.read(name)
            record=json.loads(trajectory_raw); t=record['trajectory']
            if ([r['step'] for r in t]!=list(range(1,episode['steps']+1))
                    or t[-1]['is_success']!=episode['success']
                    or any(r['initial_state_id']!=episode['initial_state_id'] for r in t)):
                raise ValueError('Trajectory summary mismatch')
            q=[float(r['joint_qpos']) for r in t]
            if not all(math.isfinite(v) for v in q):raise ValueError('Nonfinite drawer position')
            displacement=math.dist(t[-1]['target_xyz'],record['initial']['target_xyz'])
            rows.append(dict(seed=episode['seed'],initial_state_id=episode['initial_state_id'],
                success=episode['success'],ever_contact=any(r['grasp_contact'] for r in t),
                ever_within_5cm=any(r['eef_bowl_distance']<.05 for r in t),
                first_logged_qpos=q[0],final_qpos=q[-1],max_qpos=max(q),
                ever_closed=any(v>0 for v in q),final_closed=q[-1]>0,
                final_open=q[-1]<-.14,closed_motion_over_5cm=q[-1]-q[0]>.05,
                final_target_displacement_m=displacement,
                first_closed_step=next((r['step'] for r in t if r['joint_qpos']>0),None),
                source_sha256=hashlib.sha256(trajectory_raw).hexdigest()))
    keys=('success','ever_contact','ever_within_5cm','ever_closed','final_closed','final_open','closed_motion_over_5cm')
    return dict(model_sha256=models,summary_sha256=hashlib.sha256(raw).hexdigest(),
        archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),episodes=rows,
        totals=dict(episodes=len(rows),**{key:sum(r[key] for r in rows) for key in keys}),
        mean_final_target_displacement_m=statistics.mean(r['final_target_displacement_m'] for r in rows))


def main():
    """Write post-hoc drawer-motion diagnostics with explicit thresholds and source hashes, without new simulation."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=ROOT/'third_party/LIBERO/libero/libero/envs/objects/articulated_objects.py'
    result=dict(scope='posthoc_final_model_diagnostics',thresholds=dict(open_qpos_lt=-.14,closed_qpos_gt=0,
        final_minus_first_logged_qpos_gt=.05,reach_distance_lt=.05),
        predicate_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),groups={},
        note='Thresholds match WoodenCabinet is_open/is_close in frozen LIBERO. Closure displacement uses step 1 because reset qpos is absent. Task starts open; goal is In, not an additional Open constraint. Post-hoc correlations do not prove contact cause, reward exploitation, or that preserving openness would enable success. No training, evaluation protocol, or scores changed.')
    for base in args.archives:
        result['groups'][str(base)]={mode:summarize(base,mode) for mode in ('deterministic','sampled')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({name:{mode:data['totals'] for mode,data in group.items()} for name,group in result['groups'].items()},indent=2))


if __name__=='__main__':main()
