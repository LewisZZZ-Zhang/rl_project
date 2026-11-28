"""Compare serial and parallel evaluation on fixed joint-policy checkpoints."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize

from rl_project.parallel_evaluation import evaluate_parallel
from rl_project.evaluation_protocol import require_official50
from reevaluate_base_official50 import RawSpace
from run_report_ppo import configure_computation,make_encoder,evaluate,write,sha
from run_joint_ppo import policy_digest


def main():
    """Record equivalence and timings, never publish short-probe research scores."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--full50',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    protocol=json.loads((args.run/'protocol.json').read_text());configure_computation(protocol)
    ids=list(range(50)) if args.full50 else [30,31,32,33]
    model_path=args.run/'initial_model.zip';norm_path=args.run/'initial_normalization.pkl'
    hashes=dict(model_sha256=sha(model_path),normalization_sha256=sha(norm_path))
    reference=json.loads((args.run/'initial_evaluation/joint_summary.json').read_text())
    if not reference['complete'] or any(reference[k]!=v for k,v in hashes.items()):
        raise ValueError('Require complete serial reference for this exact checkpoint')
    encoder=make_encoder('cuda');model=PPO.load(model_path,device='cuda')
    norm=VecNormalize.load(norm_path,DummyVecEnv([RawSpace]));norm.training=False
    initial=policy_digest(model.policy);rows=[];started=time.time()
    write(args.output/'protocol.json',dict(engineering_only=True,ids=ids,tasks=protocol['tasks'],source=str(args.run),workers=4,
          original_protocol_sha256=sha(args.run/'protocol.json'),source_sha256=sha(Path('src/rl_project/parallel_evaluation.py')),**hashes))
    try:
        for task in protocol['tasks']:
            outcomes={}
            serial_folder=args.output/task/'serial'
            for kind in ['serial','parallel']:
                write(args.output/'progress.json',dict(running=True,pid=os.getpid(),task=task,method=kind))
                folder=args.output/task/kind
                if kind=='serial' and args.full50:
                    serial_folder=args.run/'initial_evaluation'/task
                    outcomes[kind]=json.loads((serial_folder/'summary.json').read_text())
                    require_official50(outcomes[kind])
                    outcomes[kind]['wall_including_cleanup']=outcomes[kind]['elapsed_seconds']
                    continue
                fn=evaluate if kind=='serial' else evaluate_parallel
                t=time.time();outcomes[kind]=fn(model,norm,encoder,task,protocol['horizon'],folder,ids,[30],protocol['evaluation_seed'],scope='engineering equivalence benchmark; not a research success-rate result')
                outcomes[kind]['wall_including_cleanup']=time.time()-t
            diffs=[]
            for sid in ids:
                with np.load(serial_folder/f'state{sid}.npz') as a,np.load(args.output/task/'parallel'/f'state{sid}.npz') as b:
                    same_shape=all(a[k].shape==b[k].shape for k in a.files)
                    diffs.append(dict(initial_state_id=sid,same_shapes=same_shape,success_matches=bool(a['success'][-1])==bool(b['success'][-1]),
                         all_arrays_exact=same_shape and all(np.array_equal(a[k],b[k]) for k in a.files),
                         action_max_abs=float(np.max(np.abs(a['actions']-b['actions']))) if same_shape else None,
                         state_max_abs=float(np.max(np.abs(a['state']-b['state']))) if same_shape else None))
            rows.append(dict(task=task,episodes_compared=len(ids),serial_seconds=outcomes['serial']['wall_including_cleanup'],parallel_seconds=outcomes['parallel']['wall_including_cleanup'],comparisons=diffs,
                             timing_scope='historical serial under different load' if args.full50 else 'fresh serial then parallel under concurrent training load'))
            assert policy_digest(model.policy)==initial and sha(model_path)==hashes['model_sha256'] and sha(norm_path)==hashes['normalization_sha256']
            write(args.output/'comparison.json',dict(complete=len(rows)==4,engineering_only=True,all_trajectories_exact=all(c['all_arrays_exact'] for r in rows for c in r['comparisons']),
                  all_success_flags_match=all(c['success_matches'] for r in rows for c in r['comparisons']),tasks=rows,
                  elapsed_seconds=time.time()-started,source_weights_unchanged=True,experiment_success_rate=None,reset_history='replay_serial_prefix_v1'))
        write(args.output/'progress.json',dict(running=False,complete=True,stage='complete'))
    except BaseException as exc:
        write(args.output/'error.json',dict(error=repr(exc),pid=os.getpid()));raise
    finally:norm.close()


if __name__=='__main__':main()
