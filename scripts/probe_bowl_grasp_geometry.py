"""Privileged scripted grasp probes on training initial states, never PPO results."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch
from diagnose_bowl_policy import measure
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.grasp_clearance_reward import potential_value
from rl_project.paths import ROOT

PROBES = [('center_origin',0.,0.),('center_above3cm',0.,.03),
          ('center_above6cm',0.,.06),('offset_x4cm_above3cm',.04,.03)]


def original_potential(row):
    return float(-.35*np.tanh(row['eef_bowl_distance']/.18)-.65*np.tanh(row['bowl_target_distance']/.30))


def record(env,initial_z):
    row=dict(env._info(),**measure(env,initial_z))
    row['reach_place_potential']=original_potential(row)
    row['grasp_clearance_potential']=potential_value(row['eef_bowl_distance'],row['bowl_target_distance'],
        row['target_xyz'][2]+.04-row['bowl_xyz'][2],row['grasp_contact'])
    return row


def geometry(env):
    native=env.native;model=native.sim.model;data=native.sim.data
    obj=native.objects_dict['akita_black_bowl_1']; bounds=[]
    for name in obj.contact_geoms:
        gid=model.geom_name2id(name)
        if int(model.geom_type[gid])!=6:raise ValueError('Review non-box bowl collision geometry')
        half=np.abs(data.geom_xmat[gid].reshape(3,3))@model.geom_size[gid]
        bounds.append((data.geom_xpos[gid]-half,data.geom_xpos[gid]+half))
    return dict(collision_min_xyz=np.min([r[0] for r in bounds],axis=0).tolist(),
                collision_max_xyz=np.max([r[1] for r in bounds],axis=0).tolist(),
                bowl_body_xyz=data.body_xpos[native.obj_body_id['akita_black_bowl_1']].tolist(),
                bowl_body_rotation=data.body_xmat[native.obj_body_id['akita_black_bowl_1']].reshape(3,3).tolist(),
                eef_site_rotation=data.site_xmat[native.robots[0].eef_site_id].reshape(3,3).tolist(),
                collision_boxes=len(bounds))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/native-5090/kl-bowl/long.json').read_text())
    if fingerprint()!=cfg['fingerprint'] or '5090' not in torch.cuda.get_device_name(0):
        parser.error('Require frozen native 5090 runtime')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(1); episodes=[]; initial_geometries={}
    env=LadderEnv('place_bowl','train',250,vision=False,render_mode='rgb_array')
    try:
        controller=env.native.robots[0].controller
        if (not controller.use_delta or not np.allclose(controller.output_max[:3],.05)
                or not np.allclose(controller.output_min[:3],-.05)):
            raise ValueError('Expected relative Cartesian controller with reviewed translation scaling')
        for name,x_offset,z_offset in PROBES:
            for state in range(4):
                env.reset(seed=997+state,options={'initial_state_id':state})
                native=env.native;initial_z=float(native.sim.data.body_xpos[native.obj_body_id['akita_black_bowl_1']][2])
                initial=record(env,initial_z);g=geometry(env)
                if state in initial_geometries and g!=initial_geometries[state]:raise ValueError('Unmatched probe resets')
                initial_geometries[state]=g
                # Freeze scripted world targets from the initial object origin, not from learned predictions.
                grip_target=np.array(initial['bowl_xyz'])+np.array([x_offset,0.,z_offset])
                hover=grip_target.copy();hover[2]=initial_z+.15
                lift=grip_target.copy();lift[2]=initial_z+.25
                trajectory=[];writer=imageio.get_writer(args.output/f'{name}_state{state}.mp4',fps=20) if state==0 else None
                try:
                    if writer is not None:writer.append_data(env.render())
                    for step in range(250):
                        phase='hover' if step<40 else 'descend' if step<80 else 'close' if step<100 else 'lift' if step<200 else 'hold'
                        target=hover if phase=='hover' else grip_target if phase in ('descend','close') else lift
                        eef=native.sim.data.site_xpos[native.robots[0].eef_site_id].copy()
                        action=np.zeros(7,dtype=np.float32)
                        action[:3]=np.clip(.5*(target-eef)/.05,-.5,.5)
                        action[6]=-1. if step<80 else 1.
                        _,reward,done,truncated,_=env.step(action)
                        row=dict(step=step+1,phase=phase,action=action.tolist(),native_reward=reward,**record(env,initial_z))
                        trajectory.append(row)
                        if writer is not None:writer.append_data(env.render())
                        if done or truncated:break
                finally:
                    if writer is not None:writer.close()
                raw=json.dumps(dict(initial=initial,grip_target_xyz=grip_target.tolist(),trajectory=trajectory),indent=2)+'\n'
                (args.output/f'{name}_state{state}_trajectory.json').write_text(raw)
                episodes.append(dict(probe=name,initial_state_id=state,steps=len(trajectory),
                    ever_grasp=any(r['grasp_contact'] for r in trajectory),max_lift=max(r['bowl_lift'] for r in trajectory),
                    final_lift=trajectory[-1]['bowl_lift'],final_contact=trajectory[-1]['grasp_contact'],
                    success=trajectory[-1]['is_success'],trajectory_sha256=hashlib.sha256(raw.encode()).hexdigest()))
    finally:env.close()
    result=dict(engineering_only=True,privileged_scripted_actions=True,learned_policy=False,training_steps=0,
        initial_state_split='train',initial_state_ids=list(range(4)),probes=PROBES,episodes=episodes,
        initial_geometries=initial_geometries,fingerprint=fingerprint(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        measurement_source_sha256=hashlib.sha256(Path(inspect.getfile(measure)).read_bytes()).hexdigest(),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip()),
        note='Uses privileged bowl position for diagnostic actions on four training initial states. No learned policy or formal success claim. No rotations are commanded; native orientation controller remains active. Targets, phase lengths and four probes were fixed before running. No full placement phase. All probes and failures retained.')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(episodes,indent=2))


if __name__=='__main__':main()
