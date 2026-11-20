"""One native224 frozen-vision contract for BC data and online PPO observations."""
import copy
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl_project.paths import ROOT
from rl_project.siglip_features import SiglipVectorObservations, SiglipProjection
from rl_project.siglip_resolution_train import load_encoder

ARCHIVE=ROOT/'doc/results/frozen_vision_preparation/native224_v1'
CACHE=ROOT/'outputs/bowl_demonstrations/native224_siglip_cache_v1'
NATIVE=ROOT/'outputs/bowl_demonstrations/native224_v1'
VISION_CONFIG=ROOT/'configs/native-5090/siglip-resolution/formal.json'
PARENT_CONFIG=ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(ok,message):
    if not ok:raise ValueError(message)


def verified_spec():
    hashes=read(ARCHIVE/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(ARCHIVE)) for p in ARCHIVE.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete prepared visual archive')
    for name,digest in hashes.items():require(sha(ARCHIVE/name)==digest,'Changed preparation evidence: '+name)
    proof=read(ARCHIVE/'verification.json');data=read(CACHE/'summary.json');render=read(NATIVE/'summary.json')
    require(proof['passed'] and proof['selected_transitions']==6369 and proof['online_offline_exact_checks']==42
        and proof['gradient_updates']==proof['ppo_transitions']==0,'Unverified visual preparation')
    require(sha(CACHE/'summary.json')==sha(ARCHIVE/'features/summary.json')
        and sha(NATIVE/'summary.json')==sha(ARCHIVE/'render/summary.json'),'Dataset summary changed')
    require(data['encoder_unchanged'] and data['buffers_unchanged'] and data['selected_training_states']==[i for i in range(30) if i!=28],
        'Visual backbone or demonstration selection changed')
    require(render['protocol']['initial_state_split']=='train' and render['protocol']['initial_state_ids']==list(range(30)),
        'Demonstrations must be from original training states')
    for name,digest in render['protocol']['source_sha256'].items():require(sha(ROOT/name)==digest,'Changed rendering dependency')
    spec=read(VISION_CONFIG)['visual_representation']
    require(spec==data['protocol']['visual_representation'],'Different cached and live visual encoders')
    for path,key in [(ROOT/'src/rl_project/siglip_resolution.py','source_sha256'),(ROOT/'src/rl_project/siglip_features.py','parent_source_sha256')]:
        require(sha(path)==spec[key],'Changed common visual implementation')
    require(sha(ROOT/spec['asset_manifest'])==spec['asset_manifest_sha256'],'Changed pretrained asset manifest')
    return dict(visual_representation=spec,cache_summary_sha256=sha(CACHE/'summary.json'),
        native_summary_sha256=sha(NATIVE/'summary.json'),preparation_archive_sha256=sha(ARCHIVE/'archive_sha256.json'),
        input_module_sha256=sha(Path(__file__)),robot_state_dim=8,raw_camera_shape=[3,224,224],
        encoded_camera_dim=3072,projection_per_camera=128,selected_state_ids=data['selected_training_states'],
        samples=6369,offline_online_path='same Native224Siglip.encode_observations; same processor; raw state normalized separately')


def load_demonstrations(spec=None):
    current=verified_spec();require(spec is None or spec==current,'Frozen input specification changed')
    summary=read(CACHE/'summary.json');values={k:[] for k in ('state','agentview','wrist','actions')}
    for state in current['selected_state_ids']:
        row=summary['episodes'][state];path=CACHE/row['file']
        require(row['initial_state_id']==state and row['native_success'] and sha(path)==row['file_sha256'],'Invalid selected cached demonstration')
        with np.load(path,allow_pickle=False) as z:
            n=len(z['actions'])
            require(z['state'].shape==(n+1,8) and z['actions'].shape==(n,7),'Wrong raw state/action dimensions')
            for key in ('agentview','wrist'):require(z[key].shape==(n+1,3072) and z[key].dtype==np.float32,'Expected frozen vectors, not image tensors')
            for key in values:values[key].append(z[key] if key=='actions' else z[key][:-1])
    result={k:np.concatenate(v) for k,v in values.items()}
    require(len(result['actions'])==6369 and all(np.isfinite(v).all() for v in result.values()),'Incomplete or nonfinite selected data')
    return result


class Raw224SpaceEnv(gym.Env):
    """Declare raw observation spaces for saved normalization, without simulation."""
    def __init__(self):
        self.observation_space=gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(0,255,(3,224,224),np.uint8),wrist=gym.spaces.Box(0,255,(3,224,224),np.uint8)))
        self.action_space=gym.spaces.Box(-1.,1.,(7,),np.float32)
    def reset(self,*,seed=None,options=None):raise RuntimeError('Space-only BC environment must not reset')
    def step(self,action):raise RuntimeError('Space-only BC environment must not step')


def make_encoder(spec=None):
    current=verified_spec();require(spec is None or spec==current,'Encoder and dataset contract differ')
    return load_encoder(read(VISION_CONFIG))


def space_pipeline(encoder,envs=4):
    raw=DummyVecEnv([Raw224SpaceEnv for _ in range(envs)])
    norm=VecNormalize(raw,norm_obs_keys=['state'],norm_reward=False)
    return norm,SiglipVectorObservations(norm,encoder)


def learner_parameters(seed):
    result=copy.deepcopy(read(PARENT_CONFIG)['ppo_parameters'])
    result['policy_kwargs']=dict(net_arch=dict(pi=[64,64],vf=[64,64]),
        features_extractor_class=SiglipProjection,features_extractor_kwargs=dict(camera_features=128))
    result['seed']=seed
    return result
