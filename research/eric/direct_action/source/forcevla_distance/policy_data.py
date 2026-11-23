"""Only measured EEF, images and language enter policy samples."""
import re
import numpy as np

STATE_SCHEMA="eef_xyz_rotation6_opening_v2"

def parse_distance(prompt):
    m=re.fullmatch(r'Push the block ([0-9]+(?:\.[0-9]+)?) centimeters forward\.',str(prompt))
    if m is None or float(m[1])<=0: raise ValueError('invalid distance instruction')
    return float(m[1])/100.

def eef_features(states):
    """Continuous measured pose: xyz, first two rotation-matrix columns, opening."""
    from scipy.spatial.transform import Rotation
    states=np.asarray(states,dtype=np.float32)
    if states.ndim!=2 or states.shape[1]!=7 or not np.isfinite(states).all():raise ValueError('expected measured seven-channel EEF state')
    rotation=Rotation.from_rotvec(states[:,3:6]).as_matrix()[:,:,:2].reshape(-1,6)
    return np.concatenate([states[:,:3],rotation,states[:,6:7]],axis=-1).astype(np.float32)

def policy_sample(states,t,images,prompt,variant):
    states=np.asarray(states,dtype=np.float32)
    if states.ndim!=2 or states.shape[1]!=7 or not 0<=t<len(states): raise ValueError('expected measured seven-channel EEF state')
    if variant not in ('text','scalar','history','goalhistory'): raise ValueError('unknown arm')
    states=eef_features(states)
    out={'state':states[t].copy(),'initial_eef_state':states[0].copy(),
         'image':images['distance_front'],'wrist_image':images['robot0_eye_in_hand'],'prompt':prompt}
    if variant!='text': out['goal_distance_m']=np.float32(parse_distance(prompt))
    if variant in ('history','goalhistory'):
        indices=t+np.arange(-9,1)
        out['eef_history']=states[np.maximum(indices,0)].copy()
        out['eef_history_mask']=indices>=0
    return out


def prepare_assets(root,output):
    import json
    from pathlib import Path
    import h5py
    from forcevla_distance.dataset import atomic_json,file_hash,require_physics_gate
    root,output=Path(root),Path(output);require_physics_gate(root)
    receipt=json.loads((root/'VALIDATED.json').read_text())
    if not receipt.get('validated') or receipt['episodes']!=200:raise ValueError('validated 200 episodes required')
    states=[];actions=[]
    for row in receipt['files']:
        p=root/row['path']
        if file_hash(p)!=row['sha256']:raise ValueError('modified episode')
        with h5py.File(p) as f:
            states.append(eef_features(f['observations/state'][:-1]));actions.append(f['actions/pose_gripper'][:])
    def stats(arrays):
        x=np.concatenate(arrays).astype(np.float64)
        x=np.pad(x,((0,0),(0,32-x.shape[1])))
        return dict(mean=x.mean(0).tolist(),std=np.maximum(x.std(0),1e-3).tolist(),q01=np.quantile(x,.01,axis=0).tolist(),q99=np.quantile(x,.99,axis=0).tolist())
    path=output/'distance'/'norm_stats.json'
    atomic_json(path,{'norm_stats':{'state':stats(states),'actions':stats(actions)}})
    provenance={'state_schema':STATE_SCHEMA,'dataset_sha256':receipt['dataset_sha256'],'norm_stats_sha256':file_hash(path),'episodes':200,'action_frame':'world_delta_xyz_world_rotvec_gripper'}
    atomic_json(output/'provenance.json',provenance);return provenance


class DistanceDataset:
    def __init__(self,root,stats_path,variant,action_horizon=32):
        import json
        from pathlib import Path
        import h5py
        from forcevla_distance.dataset import file_hash,require_physics_gate
        self.root=Path(root);self.variant=variant;self.horizon=action_horizon
        require_physics_gate(root)
        receipt=json.loads((self.root/'VALIDATED.json').read_text())
        provenance=json.loads((Path(stats_path).parent.parent/'provenance.json').read_text())
        validate_assets_identity(receipt,provenance,stats_path)
        self.episodes=[]
        for row in receipt['files']:
            p=self.root/row['path']
            if file_hash(p)!=row['sha256']:raise ValueError('modified demonstration')
            with h5py.File(p) as f:self.episodes.append((p,f['observations/state'][:],f['actions/pose_gripper'][:],str(f.attrs['instruction'])))
        self.indices=[(e,t) for e,row in enumerate(self.episodes) for t in range(len(row[2]))]
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        import h5py
        e,t=self.indices[index];path,state,actions,prompt=self.episodes[e]
        with h5py.File(path) as f:images={k:f['observations/images'][k][t] for k in ('distance_front','robot0_eye_in_hand')}
        out=policy_sample(state,t,images,prompt,self.variant)
        indices=t+np.arange(self.horizon);valid=indices<len(actions)
        chunk=actions[np.minimum(indices,len(actions)-1)].copy();chunk[~valid]=0
        return dict(out,actions=chunk,action_valid_mask=valid)


def validate_assets_identity(receipt,provenance,stats_path):
    from forcevla_distance.dataset import file_hash
    if provenance.get('state_schema')!=STATE_SCHEMA:raise ValueError('stale EEF state representation in normalization')
    if not receipt.get('validated') or receipt['episodes']!=200 or provenance['dataset_sha256']!=receipt['dataset_sha256'] or provenance['norm_stats_sha256']!=file_hash(stats_path):raise ValueError('dataset/statistics identity mismatch')
