"""Compare paired engineering probes without deriving a research success score."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare_arrays(left,right):
    """Report maximum numerical divergence in matched saved arrays."""
    with np.load(left) as a,np.load(right) as b:
        assert set(a.files)==set(b.files)
        return {k:float(np.max(np.abs(a[k].astype(np.float64)-b[k].astype(np.float64))))
                for k in a.files if not np.array_equal(a[k],b[k])}


def main():
    """Require both complete two-rollout copies in both execution modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    read = lambda p:json.loads(p.read_text())
    groups = []
    for mode in ['default','deterministic']:
        left,right = [args.output/f'{mode}_{copy}' for copy in ['a','b']]
        a,b = [read(p/'result.json') for p in [left,right]]
        assert a['complete'] and b['complete'] and a['transitions']==b['transitions']==2048
        assert a['engineering_only'] and b['engineering_only']
        assert a['source_sha256']==b['source_sha256'] and a['script_sha256']==b['script_sha256']
        assert a['deterministic_algorithms']==b['deterministic_algorithms']==(mode=='deterministic')
        rows = []
        for step in [1024,2048]:
            x,y = [read(p/f'step{step}/comparison_fields.json') for p in [left,right]]
            fields = {}
            for key,value in x['before'].items():
                other=y['before'][key]
                fields[key] = dict(exact=value==other)
                if isinstance(value,dict):
                    fields[key]['different_keys']=[k for k in value if value[k]!=other[k]]
            rows.append(dict(steps=step,before=fields,
                after_policy_exact=x['after_policy']==y['after_policy'],
                completed_epochs=[x['completed_epochs'],y['completed_epochs']],
                rollout_max_abs_difference=compare_arrays(left/f'step{step}/rollout.npz',right/f'step{step}/rollout.npz'),
                policy_max_abs_difference=compare_arrays(left/f'step{step}/policy.npz',right/f'step{step}/policy.npz')))
        groups.append(dict(mode=mode,initial_policy_exact=a['initial_policy']==b['initial_policy'],
                           final_policy_exact=a['final_policy']==b['final_policy'],steps=rows))
    result=dict(complete=True,engineering_only=True,experiment_success_rate=None,groups=groups,
                scope='two real PPO rollouts per copy; not full-training reproducibility or task performance')
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({g['mode']:dict(initial=g['initial_policy_exact'],final=g['final_policy_exact'],
          steps=[dict(steps=r['steps'],before={k:v['exact'] for k,v in r['before'].items()},
                      after_policy_exact=r['after_policy_exact'],
                      max_policy_difference=max(r['policy_max_abs_difference'].values(),default=0)) for r in g['steps']])
          for g in groups}))


if __name__=='__main__':
    main()
