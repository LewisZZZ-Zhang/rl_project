"""Frozen paired scenes; object truth is evaluator/teacher only."""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import numpy as np

TRAIN_DISTANCES_CM = (5., 7.5, 10., 15., 20.)
INTERPOLATION_DISTANCES_CM = (6.25, 8.75, 12.5, 16.25, 18.75)
EXTRAPOLATION_DISTANCES_CM = (24., 28.)
PROTOCOL_VERSION = 'distance_v1'
EPISODE_SECONDS = 10.
FINAL_WINDOW_SECONDS = .5

@dataclass(frozen=True)
class DistanceEpisode:
    family: int = 0
    target_distance_cm: float = 10.
    regime: str = 'train'
    mass_kg: float = .5
    friction: float = .35
    start_x: float = -.02
    start_y: float = -.16
    yaw: float = 0.
    color: tuple = (.2,.45,.7,1.)
    seed: int = 42000

    @property
    def axis(self): return np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.])
    @property
    def start(self): return np.array([self.start_x,self.start_y,.96])
    @property
    def distance_m(self): return self.target_distance_cm / 100.
    @property
    def instruction(self): return f'Push the block {self.target_distance_cm:g} centimeters forward.'
    @property
    def episode_id(self): return f'{self.regime}_s{self.family:03d}_d{self.target_distance_cm:g}'
    @property
    def physics_hash(self):
        d=asdict(self)
        for key in ('target_distance_cm','regime'): d.pop(key)
        return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()

def scene_family(index, *, regime='train'):
    seed={'train':42000,'eval':62000,'development':91000}[regime]+index
    rng=np.random.default_rng(seed)
    return DistanceEpisode(family=index,regime=regime,seed=seed,
        mass_kg=float(rng.uniform(.45,.55)),friction=float(rng.uniform(.3,.4)),
        start_x=float(rng.uniform(-.04,0.)),start_y=float(rng.uniform(-.18,-.14)),
        yaw=float(rng.uniform(-.04,.04)),color=tuple(rng.uniform(.15,.8,3))+(1.,))

def training_scenes():
    return [replace(scene_family(i),target_distance_cm=d) for i in range(40) for d in TRAIN_DISTANCES_CM]

def evaluation_scenes():
    return [replace(scene_family(i,regime='eval'),regime=r,target_distance_cm=d)
        for r,ds in [('id',TRAIN_DISTANCES_CM),('interpolation',INTERPOLATION_DISTANCES_CM),('extrapolation',EXTRAPOLATION_DISTANCES_CM)]
        for d in ds for i in range(20)]

def score_episode(scene,time_s,block_position,*,initial_position=None):
    t,p=np.asarray(time_s),np.asarray(block_position)
    if t.ndim!=1 or p.shape!=(len(t),3) or len(t)<1 or not np.isfinite(t).all() or not np.isfinite(p).all() or np.any(np.diff(t)<=0):
        raise ValueError('invalid scorer trace')
    origin=scene.start if initial_position is None else np.asarray(initial_position)
    window=(t>=EPISODE_SECONDS-FINAL_WINDOW_SECONDS-1e-7)&(t<=EPISODE_SECONDS+1e-7)
    complete=bool(len(t)==201 and np.allclose(t,np.arange(201)*.05,atol=1e-7,rtol=0.))
    supported=bool(window.any() and np.all(np.abs(p[window,2]-origin[2])<=.02))
    delta=p-origin
    along=delta@scene.axis
    lateral=np.linalg.norm(delta[:,:2]-along[:,None]*scene.axis[:2],axis=1)
    error=np.abs(along-scene.distance_m)
    return dict(protocol=PROTOCOL_VERSION,complete=complete,supported=supported,
        success_1cm=bool(complete and supported and np.all(error[window]<=.01) and np.all(lateral[window]<=.02)),
        success_2cm=bool(complete and supported and np.all(error[window]<=.02) and np.all(lateral[window]<=.02)),
        mae_m=float(error[window].mean()) if window.any() else float(error[-1]),
        achieved_distance_m=float(along[window].mean()) if window.any() else float(along[-1]),
        lateral_error_m=float(lateral[-1]))
