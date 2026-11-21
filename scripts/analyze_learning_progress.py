"""Analyze completed native training by interaction quartiles without new rollouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time


def sha(p):
    """Return the SHA256 hexadecimal digest of the file bytes at p."""
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    """Decode the JSON artifact at p."""
    return json.loads(p.read_text())


def analyze(stage):
    """Summarize completed four-worker training by episode-end quartile and retain all scheduled validation groups."""
    summary=read(stage/'audit/summary.json');cfg=summary['config']
    if read(stage/'status.json')['phase']!='complete' or cfg['envs']!=4:raise ValueError('Require a completed four-environment stage')
    width=cfg['steps']//4
    if width*4!=cfg['steps']:raise ValueError('Budget must divide into four quarters')
    rows=[];sources={}
    for entry in summary['seeds']:
        seed=entry['seed'];run=stage/'runs'/f'seed{seed}';buckets=[dict(quarter=i+1,end_step=(i+1)*width,episodes=0,successes=0) for i in range(4)]
        monitors=sorted(run.glob('train_*.monitor.csv'))
        if len(monitors)!=4:raise ValueError('Missing worker logs')
        for p in monitors:
            sources[str(p)]=sha(p);local_steps=0
            with p.open() as f:episodes=list(csv.DictReader(line for line in f if not line.startswith('#')))
            for item in episodes:
                local_steps+=int(item['l']);end_step=local_steps*4
                if not 0<end_step<=cfg['steps']:raise ValueError('Invalid completed episode end step')
                index=min((end_step-1)//width,3);buckets[index]['episodes']+=1;buckets[index]['successes']+=item['is_success']=='True'
            if not 0<=cfg['steps']//4-local_steps<cfg['horizon']:raise ValueError('Missing completed episodes')
        if sum(x['episodes'] for x in buckets)!=entry['training_episodes'] or sum(x['successes'] for x in buckets)!=entry['training_successes']:
            raise ValueError('Training aggregates disagree with audited result')
        for b in buckets:b['success_rate']=b['successes']/b['episodes']
        values=list(csv.DictReader((run/'validation.csv').open()));sources[str(run/'validation.csv')]=sha(run/'validation.csv');groups={}
        for item in values:groups.setdefault(int(item['evaluation']),[]).append(item)
        evaluations=[]
        for evaluation,items in sorted(groups.items()):
            if len(items)!=10 or [int(r['initial_state_id']) for r in items]!=list(range(30,40)):raise ValueError('Incomplete evaluation')
            evaluations.append(dict(evaluation=evaluation,step=int(items[0]['step']),success_rate=sum(float(r['success']) for r in items)/10))
        rows.append(dict(seed=seed,native_training_quarters=buckets,original_validation=evaluations))
    return dict(scope='Completed native training success frequency and scheduled validation; no new interaction',seeds=rows,
        ppo_transitions_added=0,gradient_updates_added=0,source_summary_sha256=sha(stage/'audit/summary.json'),source_sha256=sha(Path(__file__)),
        source_monitor_and_validation_sha256=sources,
        episode_assignment='Complete episodes assigned by end step; global end step equals per-worker cumulative length times four synchronous environments',
        limitations=['Training states differ from validation states; training success is not a validation estimate.',
            'Episodes crossing a quarter boundary belong to the quarter in which they end.',
            'Repeated final-step evaluations are retained; the post-update last evaluation remains primary.'])


def main():
    """Parse a completed stage and new output directory, then save the offline learning-progress analysis."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=analyze(args.stage);args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(dict(result,verified_at=time.time()),indent=2)+'\n')
    print(json.dumps(dict(seeds=len(result['seeds']),new_ppo_transitions=0,output=str(args.output))))


if __name__=='__main__':main()
