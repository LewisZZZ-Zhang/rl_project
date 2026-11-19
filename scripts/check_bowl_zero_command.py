"""Engineering-only zero-command rollouts after a completed 5090 campaign."""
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
from rl_project.paths import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completed-campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    campaign_path=args.completed_campaign/'campaign_status.json'
    campaign=json.loads(campaign_path.read_text())
    config=json.loads((args.completed_campaign/'formal/audit/summary.json').read_text())['config']
    if (campaign['phase']!='complete' or campaign['active_pid'] is not None
            or len(campaign['completed'])!=5 or any(r['exit_code'] for r in campaign['completed'])
            or config['task']!='place_bowl' or config['fingerprint']!=fingerprint()
            or config['eval_state_ids']!=list(range(30,40)) or config['horizon']!=250):
        parser.error('Require the complete matched native campaign; do not compete with formal training')
    if '5090' not in torch.cuda.get_device_name(0):
        parser.error('Engineering physics check must use the native 5090 platform')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(1)
    action=np.zeros(7,dtype=np.float32)
    records=[]; originals={}; controller_source=None
    for repeat in range(2):
        env=LadderEnv('place_bowl','validation',250,vision=False,render_mode='rgb_array')
        try:
            controller=env.native.robots[0].controller
            if not controller.use_delta or controller.impedance_mode!='fixed' or controller.control_dim!=6:
                raise ValueError('Unexpected controller: zero command semantics not reviewed')
            controller_source=Path(inspect.getfile(type(controller)))
            for state in range(30,40):
                _,info=env.reset(seed=10000+state-30,options={'initial_state_id':state})
                initial_z=float(env.native.sim.data.body_xpos[env.native.obj_body_id['akita_black_bowl_1']][2])
                initial=dict(info,**measure(env,initial_z))
                trajectory=[]; total=0.
                writer=imageio.get_writer(args.output/f'state{state}_zero_command.mp4',fps=20) if repeat==0 and state<33 else None
                try:
                    if writer is not None:writer.append_data(env.render())
                    for step in range(250):
                        _,reward,terminated,truncated,info=env.step(action)
                        total+=reward
                        trajectory.append(dict(step=step+1,action=action.tolist(),reward=reward,**info,**measure(env,initial_z)))
                        if writer is not None:writer.append_data(env.render())
                        if terminated or truncated:break
                finally:
                    if writer is not None:writer.close()
                raw=json.dumps(dict(initial=initial,trajectory=trajectory),indent=2)+'\n'
                path=args.output/f'repeat{repeat}_state{state}_trajectory.json'
                path.write_text(raw)
                if repeat==0:originals[state]=raw
                elif originals[state]!=raw:
                    raise ValueError(f'Independent repeat differs for state {state}; preserve evidence')
                final=trajectory[-1]
                records.append(dict(repeat=repeat,initial_state_id=state,steps=len(trajectory),
                    native_return=total,success=final['is_success'],initial_qpos=initial['joint_qpos'],
                    final_qpos=final['joint_qpos'],final_closed=final['joint_qpos']>0,
                    final_open=final['joint_qpos']<-.14,
                    final_minus_initial_qpos=final['joint_qpos']-initial['joint_qpos'],
                    max_eef_displacement_m=max(float(np.linalg.norm(np.asarray(r['eef_xyz'])-initial['eef_xyz'])) for r in trajectory),
                    target_displacement_m=float(np.linalg.norm(np.asarray(final['target_xyz'])-initial['target_xyz'])),
                    trajectory_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        finally:env.close()
    videos={}
    for p in sorted(args.output.glob('*.mp4')):
        reader=imageio.get_reader(p)
        try:videos[p.name]=dict(frames=reader.count_frames(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        finally:reader.close()
    for state in (30,31,32):
        count=next(r['steps'] for r in records if r['repeat']==0 and r['initial_state_id']==state)+1
        if videos[f'state{state}_zero_command.mp4']['frames']!=count:raise ValueError('Incomplete video')
    result=dict(engineering_only=True,training_steps=0,repeat_exact=True,episodes=records,videos=videos,
        fingerprint=fingerprint(),campaign_sha256=hashlib.sha256(campaign_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        measure_source_sha256=hashlib.sha256(Path(inspect.getfile(measure)).read_bytes()).hexdigest(),
        controller_source_sha256=hashlib.sha256(controller_source.read_bytes()).hexdigest(),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        note='Two independent environment instances, same ten validation states, all seven commands zero. This retains the active robot controller and gripper accumulator reset; it is not zero torque, robot removal, or a fixed world pose controller. Position goals are refreshed at current measured position each control step; drift remains possible. Compare these engineering trajectories with learned-policy diagnostics without changing task success or claiming that drawer preservation suffices for placement.')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(repeat_exact=True,episodes=20,unique_states=10,raw_engineering_videos=len(videos),
        final_closed=sum(r['final_closed'] for r in records if r['repeat']==0),
        max_abs_qpos_change=max(abs(r['final_minus_initial_qpos']) for r in records)),indent=2))


if __name__=='__main__':main()
