"""Training-state scripted placement diagnostic; never a learned policy score."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record, geometry
from probe_bowl_grasp_pose_grid import rotation_error, cabinet_contacts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument("--all-training", action="store_true", help="Extend unchanged controller to all 30 training states")
    args = parser.parse_args()
    config = json.loads((ROOT/'configs/native-5090/grasp-pose/formal.json').read_text())
    if config['fingerprint'] != fingerprint() or '5090' not in torch.cuda.get_device_name(0):
        raise ValueError('Require frozen native 5090 runtime')
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain']).strip())
    if dirty:
        raise ValueError('Commit engineering protocol before running')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT/'scripts/probe_bowl_grasp_geometry.py',
        ROOT/'scripts/probe_bowl_grasp_pose_grid.py', ROOT/'scripts/diagnose_bowl_policy.py',
        ROOT/'src/rl_project/env.py', ROOT/'src/rl_project/ladder_env.py']
    for source in sources:
        (args.output/source.name).write_bytes(source.read_bytes())
    protocol = dict(engineering_only=True, privileged_scripted_actions=True, learned_policy=False,
        training_steps=0, initial_state_split='train', initial_state_ids=list(range(30 if args.all_training else 4)), repeats=2,
        discovery_state_ids=list(range(4)), additional_state_ids=list(range(4,30)) if args.all_training else [],
        horizon=250, phases=[['hover',40],['descend',40],['close',20],['lift',60],
            ['transfer',40],['lower',30],['release',20]],
        grasp_offset_m=[.04,0,.015], hover_height_m=.15, lift_height_m=.35,
        yaw_degrees=-90, release_clearance_m=.02,
        action_limit=.5, translation_gain=.5, fingerprint=fingerprint(),
        source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=dirty,
        note='Exploratory engineering diagnostic on the four previously used discovery training states only. '
        'First 100 actions follow the existing edge-grasp controller; lift target is raised to clear the drawer. '
        'At step 160 freeze the measured eef-minus-bowl offset. Transfer and lower targets use the current '
        'drawer region center plus that offset; release begins at step 230. Native task termination remains '
        'unchanged and may occur before release; success does not imply stable release. '
        'All failures retained. Two independent environments must reproduce complete trajectories exactly. '
        'No validation or test state, PPO update, demonstration training or formal research score.')
    reference=ROOT/'outputs/bowl_grasp_geometry/full_placement_v1'
    if args.all_training:
        previous=json.loads((reference/'summary.json').read_text())
        if not previous['all_repeats_exact'] or previous['unique_training_states']!=4:
            raise ValueError('Require completed four-state discovery')
        protocol['discovery_summary_sha256']=digest(reference/'summary.json')
        protocol['note']='Fixed-controller extension to all 30 training states, with original four states reported separately. '+protocol['note'].replace('on the four previously used discovery training states only','on training states only')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(1)
    episodes = []
    for repeat in range(2):
        env = LadderEnv('place_bowl','train',250,False,render_mode='rgb_array')
        try:
            controller = env.native.robots[0].controller
            if not controller.use_delta or not np.allclose(controller.output_max,[.05,.05,.05,.5,.5,.5]):
                raise ValueError('Unexpected native action scaling')
            for state in protocol['initial_state_ids']:
                env.reset(seed=997+state, options={'initial_state_id':state})
                native=env.native; data=native.sim.data; robot=native.robots[0]
                bowl_id=native.obj_body_id['akita_black_bowl_1']
                initial_z=float(data.body_xpos[bowl_id][2])
                initial=record(env,initial_z); initial_geometry=geometry(env)
                yaw=np.deg2rad(-90)
                rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
                orientation=rz@data.site_xmat[robot.eef_site_id].reshape(3,3).copy()
                grip=np.array(initial['bowl_xyz'])+np.array(protocol['grasp_offset_m'])
                hover=grip.copy(); hover[2]=initial_z+protocol['hover_height_m']
                lift=grip.copy(); lift[2]=initial_z+protocol['lift_height_m']
                transport_offset=None; transfer_height=None; trace=[]
                name=f'state{state}_repeat{repeat}'
                writer=imageio.get_writer(args.output/f'{name}.mp4',fps=20) if repeat==0 and state in (0,1,2,3,28) else None
                try:
                    if writer is not None: writer.append_data(env.render())
                    for step in range(protocol['horizon']):
                        phase=('hover' if step<40 else 'descend' if step<80 else 'close' if step<100
                               else 'lift' if step<160 else 'transfer' if step<200 else 'lower' if step<230 else 'release')
                        eef=data.site_xpos[robot.eef_site_id].copy()
                        bowl=data.body_xpos[bowl_id].copy()
                        region=data.get_site_xpos('wooden_cabinet_1_top_region').copy()
                        if step==160:
                            transport_offset=eef-bowl
                            transfer_height=max(float(bowl[2]),float(region[2]+.08))
                        if phase=='hover': target=hover.copy()
                        elif phase in ('descend','close'): target=grip.copy()
                        elif phase=='lift': target=lift.copy()
                        else:
                            desired_bowl=region.copy()
                            desired_bowl[2]=(transfer_height if phase=='transfer'
                                             else region[2]+protocol['release_clearance_m'])
                            target=desired_bowl+transport_offset
                        action=np.zeros(7,dtype=np.float32)
                        action[:3]=np.clip(.5*(target-eef)/.05,-.5,.5)
                        error=rotation_error(orientation,data.site_xmat[robot.eef_site_id].reshape(3,3))
                        action[3:6]=np.clip(error/.5,-.5,.5)
                        action[6]=-1 if step<80 or phase=='release' else 1
                        _,reward,done,truncated,_=env.step(action)
                        trace.append(dict(step=step+1,phase=phase,action=action.tolist(),
                            commanded_eef_target=target.tolist(),native_reward=reward,
                            cabinet_contacts=cabinet_contacts(env),**record(env,initial_z)))
                        if writer is not None: writer.append_data(env.render())
                        if done or truncated: break
                finally:
                    if writer is not None: writer.close()
                result=dict(initial=initial,geometry=initial_geometry,target_orientation=orientation.tolist(),
                    grip_target=grip.tolist(),transport_offset=None if transport_offset is None else transport_offset.tolist(),
                    transfer_bowl_height=transfer_height,trajectory=trace)
                raw=json.dumps(result,indent=2)+'\n'
                path=args.output/f'{name}_trajectory.json';path.write_text(raw)
                if repeat and raw!=(args.output/f'state{state}_repeat0_trajectory.json').read_text():
                    raise ValueError(f'Independent physics repeat differs for state {state}')
                if args.all_training and state<4 and raw!=(reference/f"state{state}_repeat{repeat}_trajectory.json").read_text():
                    raise ValueError(f"Extension changed discovery trajectory for state {state}")
                row=dict(initial_state_id=state,repeat=repeat,steps=len(trace),
                    success=trace[-1]['is_success'],terminal_phase=trace[-1]['phase'],
                    grasp_at_terminal=trace[-1]['grasp_contact'],ever_grasp=any(r['grasp_contact'] for r in trace),
                    max_lift=max(r['bowl_lift'] for r in trace),final_goal_gap=trace[-1]['goal_gap'],
                    minimum_goal_gap=min(r['goal_gap'] for r in trace),
                    final_drawer_qpos=trace[-1]['joint_qpos'],
                    cabinet_contact_steps=sum(bool(r['cabinet_contacts']) for r in trace),
                    trajectory_sha256=digest(path))
                episodes.append(row); print(json.dumps(row),flush=True)
        finally:
            env.close()
    unique=[r for r in episodes if r['repeat']==0]
    summary=dict(protocol=protocol,all_repeats_exact=True,episodes=episodes,
        unique_training_states=len(unique),native_successes=sum(r['success'] for r in unique),
        successes_before_release=sum(r['success'] and r['terminal_phase']!='release' for r in unique),
        stable_release_verified=False,
        discovery_successes=sum(r['success'] for r in unique if r['initial_state_id']<4),
        additional_successes=sum(r['success'] for r in unique if r['initial_state_id']>=4))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('protocol','episodes')}),flush=True)


if __name__=='__main__':
    main()
