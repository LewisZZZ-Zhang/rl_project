"""Audit actual auxiliary batches, sample sequence, optimizer and checkpoint state."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file
from rl_project.bc_lr_train import read,digest,require
from rl_project.bc_lr_audit import audit_reuse
from rl_project.ppo_aux_bc import AuxiliaryBCPPO


def audit_auxiliary(run,config,seed):
    reuse=audit_reuse(run,config,seed)
    spec=config['auxiliary_bc'];ledger=read(run/'auxiliary_accounting.json')
    model=AuxiliaryBCPPO.load(run/'final_model.zip',device='cpu')
    rows=[json.loads(line) for line in (run/'auxiliary_batches.jsonl').read_text().splitlines()]
    steps=reuse['optimizer_steps'];rng=np.random.default_rng(seed+200000);sequence=hashlib.sha256()
    require(spec['coefficient']==model.bc_coefficient==ledger['coefficient']==.1
        and len(rows)==steps==ledger['joint_optimizer_steps']==ledger['auxiliary_minibatches']
        and ledger['sample_exposures']==steps*256 and ledger['new_initialization_updates']==0
        and ledger['inherited_initialization_updates']==10000 and ledger['ppo_transitions']==config['steps']
        and ledger['auxiliary_log_sha256']==digest(run/'auxiliary_batches.jsonl'), 'Auxiliary ledger mismatch')
    require(digest(run/'source/ppo_aux_bc.py')==spec['source_sha256']==ledger['auxiliary_source_sha256']
        and digest(run/'source/aux_bc_audit.py')==spec['audit_source_sha256']
        and digest(run/'source/bc_lr_train.py')==spec['parent_trainer_sha256'], 'Auxiliary source snapshot mismatch')
    grouped={};previous=0
    for index,row in enumerate(rows,1):
        batch=rng.integers(6369,size=256).astype('<i4').tobytes();sequence.update(batch)
        t=row['ppo_timesteps']
        require(row['auxiliary_minibatch']==index and row['coefficient']==.1
            and row['batch_indices_sha256']==hashlib.sha256(batch).hexdigest()
            and row['cumulative_indices_sha256']==sequence.hexdigest()
            and t>=previous and 0<t<=config['steps'] and t%1024==0
            and math.isfinite(row['nll']) and math.isfinite(row['weighted_nll'])
            and math.isclose(row['weighted_nll'],.1*row['nll'],rel_tol=1e-6,abs_tol=1e-6)
            and math.isclose(row['norm_count'],6369+config['envs']+t+1e-4,rel_tol=0,abs_tol=1e-6),
            'Actual auxiliary batch, normalization or order differs')
        previous=t;grouped[t]=grouped.get(t,0)+1
    require(set(grouped)==set(range(1024,config['steps']+1,1024)) and max(grouped.values())<=40,
            'Missing rollouts or impossible joint update count')
    expected=dict(auxiliary_minibatches=steps,sample_exposures=steps*256,batch_size=256,
        dataset_transitions=6369,sample_rng_seed=seed+200000,indices_sha256=sequence.hexdigest(),
        separate_auxiliary_optimizer_steps=0)
    require(model.bc_accounting==expected and all(ledger[k]==v for k,v in expected.items()),
            'Checkpoint auxiliary accounting differs from reconstructed sequence')
    saved,_,_=load_from_zip_file(run/'final_model.zip',device='cpu')
    require('_bc_stream' not in saved and not hasattr(model,'_bc_stream'),'Runtime demonstration data leaked into checkpoint')
    return dict(verified=True,**ledger,mean_nll=float(np.mean([r['nll'] for r in rows])),
        mean_weighted_nll=float(np.mean([r['weighted_nll'] for r in rows])),
        raw_log_sha256=digest(run/'auxiliary_batches.jsonl'),no_demonstrations_added_to_online_rms=True,
        inherited_initialization_audit=reuse)
