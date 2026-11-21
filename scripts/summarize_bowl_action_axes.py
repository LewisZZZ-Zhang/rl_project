"""Axis-wise commanded actions from complete archived final-policy trajectories."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

AXES=['dx','dy','dz','drotation_x','drotation_y','drotation_z','gripper']


def summarize(base,mode):
    """Validate final replay provenance and aggregate per-axis command, saturation, and command-change statistics."""
    summary_path=base/f'diagnosis_{mode}.json'
    d=json.loads(summary_path.read_text());final=json.loads((base/'audit/summary.json').read_text())
    config=final['config'];expected={(seed,state) for seed in config['seeds'] for state in config['eval_state_ids']}
    seen=[(r['seed'],r['initial_state_id']) for r in d['episodes']]
    hashes={str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in final['seeds']}
    if (d['config']!=config or d['model_sha256']!=hashes or d['action_mode']!=mode
            or set(seen)!=expected or len(seen)!=len(expected)):
        raise ValueError('Unmatched final-model coverage')
    rows=[];path=base/f'diagnosis_{mode}_trajectories.zip'
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('sha256.json'))
        for episode in d['episodes']:
            name=f"seed{episode['seed']}_state{episode['initial_state_id']}_trajectory.json"
            raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=manifest[name]:raise ValueError('Archived trajectory hash differs')
            t=json.loads(raw)['trajectory'];a=[r['action'] for r in t]
            if ([r['step'] for r in t]!=list(range(1,episode['steps']+1)) or len(a)<2
                    or t[-1]['is_success']!=episode['success']
                    or any(len(x)!=7 or any(not math.isfinite(v) or abs(v)>1 for v in x) for x in a)):
                raise ValueError('Invalid trajectory or normalized actions')
            late=[r for r in t if r['step']>100]
            rows.append(dict(seed=episode['seed'],initial_state_id=episode['initial_state_id'],steps=len(t),
                signed_mean=[statistics.mean(x[k] for x in a) for k in range(7)],
                absolute_mean=[statistics.mean(abs(x[k]) for x in a) for k in range(7)],
                saturation_fraction=[sum(abs(x[k])>=.999999 for x in a)/len(a) for k in range(7)],
                adjacent_absolute_delta=[statistics.mean(abs(b[k]-a[k]) for a,b in zip(a,a[1:])) for k in range(7)],
                downward_over_point9_fraction=sum(x[2]<-.9 for x in a)/len(a),
                upward_over_point9_fraction=sum(x[2]>.9 for x in a)/len(a),
                after_step100_downward_fraction=sum(r['action'][2]<-.9 for r in late)/len(late) if late else None,
                trajectory_sha256=manifest[name]))
    def means(items):
        """Average the seven-axis episode statistics and available directional-command fractions over the selected episodes."""
        result={key:[statistics.mean(r[key][k] for r in items) for k in range(7)] for key in
                ('signed_mean','absolute_mean','saturation_fraction','adjacent_absolute_delta')}
        for key in ('downward_over_point9_fraction','upward_over_point9_fraction','after_step100_downward_fraction'):
            values=[r[key] for r in items if r[key] is not None];result[key]=statistics.mean(values) if values else None
        result['episodes']=len(items);return result
    return dict(model_sha256=hashes,summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                trajectory_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),episodes=rows,
                mean_over_episodes=means(rows),per_seed={str(seed):means([r for r in rows if r['seed']==seed]) for seed in config['seeds']})


def main():
    """Parse archived studies and write deterministic and sampled per-axis command summaries without new simulation."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    data=dict(scope='posthoc_archived_final_model_actions',axes=AXES,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        groups={str(base):{mode:summarize(base,mode) for mode in ('deterministic','sampled')} for base in args.archives},
        note='Per-episode metrics averaged across all prescribed seeds and states; no successful examples selected. Actions are clipped normalized commands, not realized Cartesian motion or joint velocities. dz<-.9 is a descriptive threshold fixed for this post-hoc calculation, not a new success condition. Saturation and downward persistence do not prove their cause; deterministic failures cannot be attributed solely to sampled noise.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write(json.dumps(data,indent=2)+'\n')
    print(json.dumps({name:{mode:{key:record['mean_over_episodes'][key] for key in
        ('downward_over_point9_fraction','upward_over_point9_fraction','after_step100_downward_fraction')} for mode,record in group.items()} for name,group in data['groups'].items()},indent=2))


if __name__=='__main__':main()
