"""Reconcile teacher-reset work, learner budgets and Monitor episodes per worker."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from rl_project.curriculum_env import PREFIXES, ORIGINAL_PROBABILITY, curriculum_stage


def audit_curriculum_run(run,config,seed):
    run=Path(run)
    saved=json.loads((run/'curriculum_counters.json').read_text())
    budget=config['steps']//config['envs']
    if len(saved['workers'])!=config['envs'] or saved['policy_steps']!=config['steps']:
        raise ValueError('Missing worker counters or incorrect policy budget')
    groups={str(prefix):dict(episodes=0,successes=0,policy_steps=0) for prefix in PREFIXES}
    workers=[]
    for worker in range(config['envs']):
        rows=[json.loads(line) for line in (run/f'train_{worker}.curriculum.jsonl').read_text().splitlines()]
        if not rows or rows[0]['kind']!='reset' or rows[-1]['kind']!='close':
            raise ValueError('Incomplete curriculum ledger')
        with (run/f'train_{worker}.monitor.csv').open() as stream:
            next(stream);monitors=list(csv.DictReader(stream))
        resets=0;teacher_steps=0;last_learner=0;active=None;ends=[]
        rng=np.random.default_rng(seed+worker+12345)
        for row in rows:
            if (not last_learner<=row['learner_steps']<=budget
                    or row['physical_action_steps']!=row['learner_steps']+row['teacher_steps']
                    or not math.isfinite(row['teacher_seconds']) or row['teacher_seconds']<0):
                raise ValueError('Invalid worker progress or resource accounting')
            last_learner=row['learner_steps']
            if row['kind']=='reset':
                stage=curriculum_stage(row['learner_steps'],budget)
                expected=PREFIXES[stage] if rng.random()>=ORIGINAL_PROBABILITY else 0
                if (active is not None or row['curriculum_stage']!=stage
                        or row['curriculum_prefix_steps']!=expected
                        or row['engineering_forced_prefix'] or row['initial_state_id'] not in range(30)
                        or row['curriculum_original_start']!=(expected==0)):
                    raise ValueError('Unplanned reset, stage, RNG or initial state')
                resets+=1;teacher_steps+=expected;active=row
            elif row['kind']=='episode_end':
                if active is None:raise ValueError('Episode without a reset')
                length=row['learner_steps']-active['learner_steps']
                prefix=active['curriculum_prefix_steps']
                if (length!=row['policy_episode_steps'] or length<=0 or length+prefix>250
                        or row['is_success']!=row['terminated'] or row['terminated']==row['truncated']
                        or row['truncated'] and length+prefix!=250
                        or any(row[k]!=active[k] for k in ('initial_state_id','curriculum_prefix_steps','curriculum_stage','curriculum_original_start'))):
                    raise ValueError('Episode horizon or start identity mismatch')
                group=groups[str(prefix)];group['episodes']+=1;group['successes']+=int(row['is_success']);group['policy_steps']+=length
                ends.append(row);active=None
            elif row['kind']!='close':
                raise ValueError('Unknown ledger event')
            if row['teacher_steps']!=teacher_steps or row['resets']!=resets:
                raise ValueError('Hidden or missing reset teacher work')
        if len(ends)!=len(monitors):raise ValueError('Monitor and ledger episode counts differ')
        for row,monitor in zip(ends,monitors):
            if (int(monitor['l'])!=row['policy_episode_steps']
                    or (monitor['is_success']=='True')!=row['is_success']
                    or float(monitor['native_return'])!=int(row['is_success'])
                    or int(monitor['curriculum_prefix_steps'])!=row['curriculum_prefix_steps']
                    or int(monitor['curriculum_stage'])!=row['curriculum_stage']
                    or (monitor['curriculum_original_start']=='True')!=row['curriculum_original_start']):
                raise ValueError('Monitor includes teacher work or mislabeled initial state')
        counter=saved['workers'][worker]
        if counter!={key:rows[-1][key] for key in counter} or counter['learner_steps']!=budget:
            raise ValueError('Saved resource counters differ from closed ledger')
        workers.append(dict(worker=worker,**counter,completed_episodes=len(ends),unfinished_episode=active is not None))
    if saved['teacher_steps']!=sum(w['teacher_steps'] for w in workers):
        raise ValueError('Total teacher work mismatch')
    return dict(verified=True,groups=groups,workers=workers,policy_steps=saved['policy_steps'],
        teacher_steps=saved['teacher_steps'],teacher_worker_seconds=saved['teacher_worker_seconds'],
        original_start_episodes=groups['0']['episodes'],original_start_successes=groups['0']['successes'],
        assisted_start_episodes=sum(r['episodes'] for key,r in groups.items() if key!='0'),
        assisted_start_successes=sum(r['successes'] for key,r in groups.items() if key!='0'),
        note='Training success is separated by reset initialization; primary evaluation uses original validation states only.')
