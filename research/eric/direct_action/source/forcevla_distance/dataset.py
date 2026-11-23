"""Auditable force-free episodes with fail-closed dataset approval."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from forcevla_distance.protocol import DistanceEpisode,PROTOCOL_VERSION,score_episode,training_scenes

CAMERAS=('distance_front','robot0_eye_in_hand')

def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def physics_source_hash():
    h=hashlib.sha256()
    for name in ('protocol.py','environment.py','teacher.py'):
        h.update(name.encode());h.update((Path(__file__).parent/name).read_bytes())
    return h.hexdigest()

def write_episode(path,scene,result):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with h5py.File(tmp,'w') as f:
        f.attrs.update(schema='distance_hdf5_v1',protocol=PROTOCOL_VERSION,scene=json.dumps(asdict(scene)),
            episode_id=scene.episode_id,instruction=scene.instruction,physics_hash=scene.physics_hash,
            physics_source_hash=physics_source_hash(),action_frame='world_delta_xyz_world_rotvec_gripper',
            contact_steps=result['contact_steps'])
        obs=f.create_group('observations');obs['state']=np.stack([o['state'] for o in result['observations']]);obs['time_s']=result['time_s']
        images=obs.create_group('images')
        for name in CAMERAS:
            images.create_dataset(name,data=np.stack([o['images'][name] for o in result['observations']]),compression='gzip',compression_opts=1,chunks=(1,256,256,3))
        f.create_group('actions')['pose_gripper']=np.asarray(result['actions'],np.float32)
        f.create_group('truth')['block_position']=result['block_position']
        f.attrs['complete']=True
    tmp.replace(path)

def validate_episode(path):
    with h5py.File(path) as f:
        if not f.attrs.get('complete') or f.attrs.get('schema')!='distance_hdf5_v1':raise ValueError('incomplete/schema mismatch')
        if set(f['observations'])!={'state','time_s','images'} or set(f['actions'])!={'pose_gripper'}:raise ValueError('strict force-free schema mismatch')
        scene=DistanceEpisode(**json.loads(f.attrs['scene']))
        if f.attrs['physics_hash']!=scene.physics_hash or f.attrs['instruction']!=scene.instruction:raise ValueError('scene mismatch')
        if f.attrs['physics_source_hash']!=physics_source_hash():raise ValueError('stale physical source')
        state,t,action,p=(f[k][:] for k in ('observations/state','observations/time_s','actions/pose_gripper','truth/block_position'))
        if state.shape!=(201,7) or action.shape!=(200,7) or t.shape!=(201,) or p.shape!=(201,3):raise ValueError('20Hz T+1/T shape mismatch')
        if not all(np.isfinite(x).all() for x in (state,t,action,p)):raise ValueError('nonfinite episode')
        if not np.allclose(t,np.arange(201)*.05,atol=1e-7):raise ValueError('fixed ten-second clock mismatch')
        if np.any(np.abs(action[:,:3])>.025001) or np.any(np.abs(action[:,3:6])>.350001) or np.any(np.abs(action[:,6])>1):raise ValueError('controller clipping mismatch')
        if f.attrs['action_frame']!='world_delta_xyz_world_rotvec_gripper':raise ValueError('action frame mismatch')
        if int(f.attrs['contact_steps'])<10:raise ValueError('no sustained original-gripper contact')
        for name in CAMERAS:
            image=f['observations/images'][name]
            if image.shape!=(201,256,256,3) or image.dtype!=np.uint8:raise ValueError('camera mismatch')
            if any(np.std(image[i])<2 for i in (0,100,200)):raise ValueError('empty camera')
        metrics=score_episode(scene,t,p,initial_position=p[0])
        if not metrics['success_1cm']:raise ValueError(f'teacher scorer failed: {metrics}')
        return dict(episode_id=scene.episode_id,physics_hash=scene.physics_hash,scene=asdict(scene),metrics=metrics,sha256=file_hash(path))

def require_physics_gate(root):
    gate=json.loads((Path(root)/'physics_gate.json').read_text())
    if not gate.get('complete') or gate.get('passed')!=gate.get('planned') or gate.get('planned',0)<36 or gate['physics_source_hash']!=physics_source_hash():raise ValueError('missing/stale physical validity gate')
    return gate

def validate_dataset(root):
    root=Path(root);(root/'VALIDATED.json').unlink(missing_ok=True);require_physics_gate(root)
    expected={s.episode_id:s for s in training_scenes()};paths=sorted((root/'episodes').glob('*.h5'))
    if len(paths)!=200:raise ValueError('all 200 demonstrations required')
    rows=[dict(validate_episode(p),path=str(p.relative_to(root))) for p in paths]
    if {r['episode_id'] for r in rows}!=set(expected):raise ValueError('paired suite incomplete')
    if any(r['physics_hash']!=expected[r['episode_id']].physics_hash for r in rows):raise ValueError('paired scene changed')
    receipt=dict(validated=True,episodes=200,protocol=PROTOCOL_VERSION,physics_source_hash=physics_source_hash(),files=rows,
        dataset_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    atomic_json(root/'VALIDATED.json',receipt);return receipt


def require_evaluation_gate(root):
    from forcevla_distance.protocol import evaluation_scenes
    gate=json.loads((Path(root)/'EVAL_PHYSICS_VALIDATED.json').read_text())
    if not gate.get('complete') or gate.get('passed')!=240 or gate.get('planned')!=240 or gate['physics_source_hash']!=physics_source_hash():raise ValueError('evaluation physical validity gate missing/stale')
    expected={s.episode_id:s.physics_hash for s in evaluation_scenes()}
    if len(gate.get('cases',[]))!=240 or {r['episode_id']:r['physics_hash'] for r in gate['cases']}!=expected or not all(r['passed'] for r in gate['cases']):raise ValueError('evaluation physics suite mismatch')
    return gate
