"""Fixed-duration, paired 240-case object displacement evaluation."""
from forcevla_pouring.runtime import configure_deterministic_runtime
configure_deterministic_runtime()
from dataclasses import asdict,replace
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from forcevla_distance.protocol import evaluation_scenes,score_episode
from forcevla_distance.dataset import atomic_json,file_hash,require_physics_gate
from forcevla_distance.policy_data import policy_sample,STATE_SCHEMA


def aggregate(rows):
    expected={s.episode_id:s for s in evaluation_scenes()}
    if len(rows)!=240 or {r['episode_id'] for r in rows}!=set(expected) or len({r['identity_sha256'] for r in rows})!=1:raise ValueError('complete unmixed 240-case suite required')
    for row in rows:
        scene=expected[row['episode_id']]
        if row['physics_hash']!=scene.physics_hash or json.dumps(row['scene'],sort_keys=True)!=json.dumps(asdict(scene),sort_keys=True):raise ValueError('evaluation scene mismatch')
    def summary(items):
        return dict(episodes=len(items),success_1cm_rate=sum(r['success_1cm'] for r in items)/len(items),
            success_2cm_rate=sum(r['success_2cm'] for r in items)/len(items),mae_m=float(np.mean([r['mae_m'] for r in items if r['mae_m'] is not None])) if any(r['mae_m'] is not None for r in items) else None,
            displacement_error_coverage=sum(r['mae_m'] is not None for r in items)/len(items))
    return dict(complete=True,identity_sha256=rows[0]['identity_sha256'],overall=summary(rows),
        regimes={r:summary([x for x in rows if x['scene']['regime']==r]) for r in ('id','interpolation','extrapolation')},
        targets={f'{r}/{d:g}':summary([x for x in rows if x['scene']['regime']==r and x['scene']['target_distance_cm']==d])
            for r,d in sorted({(s.regime,s.target_distance_cm) for s in expected.values()})})


class DistancePolicy:
    def __init__(self,variant,checkpoint,assets):
        import jax.numpy as jnp
        from openpi.models import model
        from openpi.training.checkpoints import load_norm_stats
        from openpi.shared import nnx_utils
        from openpi import transforms
        from forcevla_distance.config import distance_config
        cfg=distance_config(variant);self.variant=variant
        self.model=cfg.model.load(model.restore_params(Path(checkpoint)/'params',dtype=jnp.bfloat16))
        data=replace(cfg.data,stats_dir=str(assets)).create(cfg.assets_dirs,cfg.model)
        self.stats=load_norm_stats(Path(checkpoint)/'assets','distance')
        self.inputs=transforms.compose([*data.data_transforms.inputs,transforms.Normalize(self.stats),*data.model_transforms.inputs])
        self.sample=nnx_utils.module_jit(self.model.sample_actions)
        self.reset_rng()
    def reset_rng(self):
        import jax
        self.rng=jax.random.key(0)
    def infer(self,obs):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation
        data=jax.tree.map(lambda x:jnp.asarray(x)[None],self.inputs(obs))
        self.rng,key=jax.random.split(self.rng)
        out=np.asarray(self.sample(key,Observation.from_dict(data),num_steps=10))[0,0]
        stat=self.stats['actions'];action=(out*(np.asarray(stat.std)+1e-6)+np.asarray(stat.mean))[:7]
        if not np.isfinite(action).all():raise ValueError('nonfinite pose policy output')
        return action


def run_case(scene,policy,*,max_steps=200):
    from forcevla_distance.environment import make_distance_env
    env=make_distance_env(scene,render=True)
    try:
        obs=env.observe();states=[obs['state']];positions=[env.truth()['block_position']];times=[obs['time_s']];actions=[];error=None
        policy.reset_rng()
        for i in range(max_steps):
            inputs=policy_sample(states,i,obs['images'],scene.instruction,policy.variant)
            try:action=policy.infer(inputs)
            except (ValueError,FloatingPointError) as exc:error=str(exc);break
            obs=env.step(action);states.append(obs['state']);positions.append(env.truth()['block_position']);times.append(obs['time_s']);actions.append(action)
        metrics=score_episode(scene,times,positions,initial_position=positions[0])
        metrics['steps']=len(actions)
        if error:metrics.update(success_1cm=False,success_2cm=False,error=error)
        return metrics,{'time_s':np.array(times),'block_position':np.array(positions),'eef_state':np.array(states),'actions':np.array(actions)}
    finally:env.close()


def partition_scenes(regime,rank,shards):
    if regime not in ('all','id','ood') or not 0<=rank<shards:raise ValueError('invalid evaluation partition')
    scenes=[s for s in evaluation_scenes() if regime=='all' or (s.regime=='id')==(regime=='id')]
    return scenes[rank::shards]


def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=['text','scalar','history','goalhistory']);p.add_argument('--checkpoint')
    p.add_argument('--assets');p.add_argument('--run-root');p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--summary',action='store_true')
    p.add_argument('--regime',choices=['all','id','ood'],default='all');p.add_argument('--rank',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--max-steps',type=int,default=200);a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    if a.summary:
        atomic_json(root/'summary.json',aggregate([json.loads(p.read_text()) for p in sorted((root/'cases').glob('*.json'))]));return
    if not 0<=a.rank<a.shards or (not a.smoke and a.max_steps!=200):raise ValueError('invalid evaluation partition or duration')
    identity=json.loads((Path(a.run_root)/('smoke_identity.json' if a.smoke else 'identity.json')).read_text())
    source=Path(__file__).resolve().parents[1];manifest=source/'SOURCE_MANIFEST.json'
    if 'source_manifest_sha256' in identity:
        if file_hash(manifest)!=identity['source_manifest_sha256']:raise ValueError('evaluation source identity changed')
        for path,sha in json.loads(manifest.read_text()).items():
            if file_hash(source/path)!=sha:raise ValueError('evaluation runtime source changed: '+path)
    elif not a.smoke:raise ValueError('formal evaluation requires frozen source identity')
    if not a.smoke and file_hash(Path(a.run_root)/'EVAL_PHYSICS_VALIDATED.json')!=identity['evaluation_physics_sha256']:raise ValueError('evaluation physical gate identity changed')
    if identity.get('state_schema')!=STATE_SCHEMA:raise ValueError('checkpoint state representation mismatch')
    expected=2 if a.smoke else 29999;checkpoint=Path(a.checkpoint)
    if checkpoint.name!=str(expected) or identity['variant']!=a.variant or identity['updates']!=expected+1 or identity['formal']==a.smoke:raise ValueError('final checkpoint identity mismatch')
    progress=json.loads((checkpoint.parent/'progress.json').read_text())
    if progress['completed_updates']!=expected+1:raise ValueError('optimizer budget incomplete')
    for name in ('params','assets','train_state','_CHECKPOINT_METADATA'):
        if not (checkpoint/name).exists():raise ValueError('checkpoint incomplete')
    identity['checkpoint_metadata_sha256']=file_hash(checkpoint/'_CHECKPOINT_METADATA')
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();policy=DistancePolicy(a.variant,a.checkpoint,a.assets)
    scenes=partition_scenes(a.regime,a.rank,a.shards)
    if a.smoke:scenes=scenes[:1]
    for scene in scenes:
        path=root/'cases'/f'{scene.episode_id}.json'
        if path.exists():
            if json.loads(path.read_text())['identity_sha256']!=digest:raise ValueError('stale evaluation case')
            continue
        if time.time()+300>=float(os.environ.get('FAVLA_TRAIN_DEADLINE','inf')):raise SystemExit(75)
        metrics,trace=run_case(scene,policy,max_steps=a.max_steps)
        row=dict(metrics,formal=not a.smoke,episode_id=scene.episode_id,scene=asdict(scene),physics_hash=scene.physics_hash,identity_sha256=digest)
        atomic_json(path,row);(root/'traces').mkdir(exist_ok=True);np.savez_compressed(root/'traces'/f'{scene.episode_id}.npz',**trace)
    if not a.smoke and a.shards==1 and a.regime=='all':atomic_json(root/'summary.json',aggregate([json.loads(p.read_text()) for p in sorted((root/'cases').glob('*.json'))]))

if __name__=='__main__':main()
