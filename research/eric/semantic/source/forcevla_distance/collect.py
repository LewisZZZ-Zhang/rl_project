"""Parallel physical gates and immutable paired demonstration collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path
import numpy as np
from forcevla_distance.protocol import scene_family,training_scenes,evaluation_scenes,TRAIN_DISTANCES_CM,INTERPOLATION_DISTANCES_CM,EXTRAPOLATION_DISTANCES_CM
from forcevla_distance.dataset import atomic_json,physics_source_hash,require_physics_gate,write_episode,validate_episode,validate_dataset
from forcevla_distance.teacher import run_teacher


def execute_case(mode,root,scene):
    root=Path(root)
    if mode=='collect':
        path=root/'episodes'/f'{scene.episode_id}.h5'
        if not path.exists():write_episode(path,scene,run_teacher(scene,render=True))
        return validate_episode(path)
    render=mode=='preflight' and scene.family==0 and scene.target_distance_cm in (5.,20.,28.)
    result=run_teacher(scene,render=render)
    row=dict(episode_id=scene.episode_id,physics_hash=scene.physics_hash,**result['metrics'],contact_steps=result['contact_steps'])
    row['passed']=bool(row['success_1cm'] and row['contact_steps']>=10)
    if render:
        import imageio.v2 as imageio
        path=root/'previews'/f'{scene.episode_id}.mp4';path.parent.mkdir(parents=True,exist_ok=True)
        frames=[np.concatenate([o['images']['distance_front'],o['images']['robot0_eye_in_hand']],axis=1) for o in result['observations']]
        imageio.mimwrite(path,frames,fps=20,quality=7,output_params=['-threads','1'])
        imageio.imwrite(path.with_suffix('.png'),np.concatenate([frames[i] for i in (0,100,200)],axis=0))
    return row


def run(mode,root,workers=1):
    root=Path(root);rows=[]
    if mode=='validate':return validate_dataset(root)
    if mode=='collect':require_physics_gate(root);scenes=training_scenes()
    elif mode=='evalpreflight':scenes=evaluation_scenes()
    else:
        targets=TRAIN_DISTANCES_CM+INTERPOLATION_DISTANCES_CM+EXTRAPOLATION_DISTANCES_CM
        scenes=[replace(scene_family(f,regime='development'),target_distance_cm=d) for f in range(3) for d in targets]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[pool.submit(execute_case,mode,str(root),scene) for scene in scenes]
        for future in as_completed(jobs):
            row=future.result();rows.append(row);print(f'{len(rows)}/{len(scenes)} {row}',flush=True)
            if mode=='collect':atomic_json(root/'collection_progress.json',dict(completed=len(rows),planned=200,episode_id=row['episode_id']))
            else:
                name='physics_gate.json' if mode=='preflight' else 'EVAL_PHYSICS_VALIDATED.json'
                atomic_json(root/name,dict(complete=len(rows)==len(scenes),planned=len(scenes),passed=sum(r['passed'] for r in rows),physics_source_hash=physics_source_hash(),cases=sorted(rows,key=lambda r:r['episode_id'])))
    if mode=='collect':return validate_dataset(root)
    if not all(r['passed'] for r in rows):raise ValueError(f'{mode} physical validity gate failed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','evalpreflight','collect','validate']);p.add_argument('--root',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
    run(a.mode,a.root,a.workers)
