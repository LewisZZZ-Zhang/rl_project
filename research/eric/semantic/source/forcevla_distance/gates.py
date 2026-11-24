"""A real three-update save/restore must produce four finite controller actions."""
import hashlib
import json
from pathlib import Path
from forcevla_distance.dataset import file_hash,atomic_json


def preflight_record(run,variant):
    run=Path(run);identity=json.loads((run/'smoke_identity.json').read_text())
    checkpoint=run/'checkpoints'/f'distance_{variant}_lora'/'smoke'/'2'
    progress=json.loads((checkpoint.parent/'progress.json').read_text())
    if identity['formal'] or identity['updates']!=3 or identity['variant']!=variant or progress['completed_updates']!=3:raise ValueError('smoke optimizer identity mismatch')
    metadata=file_hash(checkpoint/'_CHECKPOINT_METADATA')
    augmented=dict(identity,checkpoint_metadata_sha256=metadata)
    digest=hashlib.sha256(json.dumps(augmented,sort_keys=True).encode()).hexdigest()
    paths=list((run/'smoke_evaluation'/'cases').glob('*.json'))
    if len(paths)!=1:raise ValueError('one checkpoint-restore smoke case required')
    row=json.loads(paths[0].read_text())
    if row.get('steps')!=4 or row.get('error') or row.get('formal') is not False or row['identity_sha256']!=digest:raise ValueError('smoke must execute four valid policy actions')
    return dict(passed=True,variant=variant,model=identity['model'],state_schema=identity['state_schema'],
        dataset_sha256=identity['dataset_sha256'],norm_stats_sha256=identity['norm_stats_sha256'],
        source_manifest_sha256=identity.get('source_manifest_sha256'),completed_updates=3,restored_policy_steps=4,
        checkpoint_metadata_sha256=metadata,case_sha256=file_hash(paths[0]))


def write_preflight(run,variant):
    record=preflight_record(run,variant);atomic_json(Path(run)/'PREFLIGHT.json',record);return record


def require_preflight(run,identity):
    record=json.loads((Path(run)/'PREFLIGHT.json').read_text())
    if record!=preflight_record(run,identity['variant']):raise ValueError('preflight artifacts changed')
    for key in ('variant','model','state_schema','dataset_sha256','norm_stats_sha256','source_manifest_sha256'):
        if record[key]!=identity.get(key):raise ValueError('preflight/formal identity mismatch: '+key)
    return record
