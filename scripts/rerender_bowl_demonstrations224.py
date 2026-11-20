"""Re-render the same frozen demonstrations at native224; verify original84 frames and physical traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record
from probe_bowl_grasp_pose_grid import cabinet_contacts

SOURCE=ROOT/'outputs/bowl_grasp_geometry/full_placement_transfer_v1'
ARCHIVE=ROOT/'doc/results/bowl_grasp_geometry/full_placement_transfer'
OLD_DATA=ROOT/'outputs/bowl_demonstrations/frozen_teacher_v1'
KEYS=('state','agentview','wrist','actions','rewards','terminated','truncated')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(array):
    digest=hashlib.sha256()
    digest.update(str(array.dtype).encode());digest.update(str(array.shape).encode());digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


def validate_arrays(arrays):
    if set(arrays)!=set(KEYS):raise ValueError('Unexpected dataset field; privileged state is forbidden')
    n=len(arrays['actions'])
    if n<1 or n>250:raise ValueError('Unexpected episode length')
    expected={'state':((n+1,8),np.float32),'agentview':((n+1,3,224,224),np.uint8),
              'wrist':((n+1,3,224,224),np.uint8),'actions':((n,7),np.float32),
              'rewards':((n,),np.float32),'terminated':((n,),np.bool_),'truncated':((n,),np.bool_)}
    for key,(shape,dtype) in expected.items():
        if arrays[key].shape!=shape or arrays[key].dtype!=dtype or not np.isfinite(arrays[key]).all():
            raise ValueError('Wrong dataset shape/dtype: '+key)
    if (np.abs(arrays['actions']).max()>1 or np.any(arrays['terminated'][:-1]) or np.any(arrays['truncated'][:-1])
            or not (arrays['terminated'][-1] or arrays['truncated'][-1])
            or not np.array_equal(arrays['rewards'],arrays['terminated'].astype(np.float32))):
        raise ValueError('Action bounds or native terminal/reward semantics differ')


def check_original_frame(env, observation, old, index):
    if not np.array_equal(observation['state'],old['state'][index]):
        raise ValueError('Original robot observation changed')
    for key,camera in (('agentview','agentview'),('wrist','robot0_eye_in_hand')):
        original84=env.native.sim.render(width=84,height=84,camera_name=camera)[::-1].transpose(2,0,1).copy()
        if not np.array_equal(original84,old[key][index]):
            raise ValueError(f'Original 84 frame differs at {index}: {key}')
        if observation[key].dtype!=np.uint8 or observation[key].shape!=(3,224,224):
            raise ValueError('Native224 observation differs from online interface')


def camera_metadata(env):
    model=env.native.sim.model;data=env.native.sim.data;result={}
    for key,name in (('agentview','agentview'),('wrist','robot0_eye_in_hand')):
        i=model.camera_name2id(name)
        result[key]=dict(name=name,fovy=float(model.cam_fovy[i]),body_id=int(model.cam_bodyid[i]),
            local_position=model.cam_pos[i].tolist(),local_quaternion=model.cam_quat[i].tolist(),
            initial_world_position=data.cam_xpos[i].tolist(),initial_world_rotation=data.cam_xmat[i].tolist())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    teacher=json.loads((SOURCE/'summary.json').read_text())
    old_summary=json.loads((OLD_DATA/'summary.json').read_text())
    if sha(OLD_DATA/'summary.json')!='5bcd74865b36ffe94321dd02271981e147b2996a649371d46579f27d14ab0fa9':
        raise ValueError('Original demonstration dataset changed')
    if (sha(SOURCE/'summary.json')!=sha(ARCHIVE/'summary.json') or not teacher['all_repeats_exact']
            or teacher['unique_training_states']!=30 or teacher['protocol']['initial_state_split']!='train'
            or teacher['protocol']['initial_state_ids']!=list(range(30))
            or teacher['protocol']['fingerprint']!=fingerprint()
            or subprocess.check_output(['git','status','--porcelain']).strip()):
        raise ValueError('Require clean Git and the frozen training-only teacher evidence')
    sources={}
    for row in teacher['episodes']:
        if row['repeat']!=0:continue
        name=f"state{row['initial_state_id']}_repeat0_trajectory.json"
        if sha(SOURCE/name)!=row['trajectory_sha256']:
            raise ValueError('Frozen teacher trajectory changed')
        sources[row['initial_state_id']]=dict(path=str((SOURCE/name).relative_to(ROOT)),sha256=row['trajectory_sha256'])
    if set(sources)!=set(range(30)):raise ValueError('Missing training state')
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(dataset_only=True,learned_policy=False,ppo_transitions=0,task='place_bowl',
        initial_state_split='train',initial_state_ids=list(range(30)),reset_seed_rule='997 + initial_state_id',
        repeats=2,all_failures_retained=True,policy_observation_keys=['state','agentview','wrist'],
        observation_alignment='observation[t] precedes action[t]; final observation is stored at T',
        arrays=list(KEYS),action_semantics='Original seven-dimensional OSC delta pose plus gripper',
        teacher_uses_privileged_geometry=True,privileged_geometry_in_policy_observation=False,
        teacher_summary_sha256=sha(SOURCE/'summary.json'),source_trajectories=sources,
        original_dataset_summary_sha256=sha(OLD_DATA/'summary.json'),
        visual_protocol=dict(raw_shape=[3,224,224],source='native MuJoCo render, no upscaling',
            camera_order=['agentview','wrist'],camera_names=['agentview','robot0_eye_in_hand'],
            orientation='vertical flip then HWC to CHW',dtype='uint8',color='RGB',
            online_observation_class='rl_project.siglip_resolution.Native224LadderEnv',
            original84_frames_verified_at_every_observation=True),
        source_sha256={str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),
                       'src/rl_project/siglip_resolution.py':sha(ROOT/'src/rl_project/siglip_resolution.py'),
                       'src/rl_project/ladder_env.py':sha(ROOT/'src/rl_project/ladder_env.py'),
                       'src/rl_project/env.py':sha(ROOT/'src/rl_project/env.py'),
                       'src/rl_project/proprio.py':sha(ROOT/'src/rl_project/proprio.py')},
        fingerprint=fingerprint(),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=False,note='Raw dataset retains all 30 states including the teacher failure. '
        'A future BC protocol must explicitly specify success filtering and trajectory-level training splits. '
        'No validation/test demonstration, policy update or learned success score is produced here.')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    state=dict(phase='running',coordinator_pid=os.getpid(),started_at=time.time(),completed=[],physical_action_steps=0)
    def write_status():
        temporary=args.output/'status.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(args.output/'status.json')
    write_status();torch.set_num_threads(1);episodes=[]
    try:
        for repeat in range(2):
            env=Native224LadderEnv('place_bowl','train',250,True)
            try:
                for initial_state in range(30):
                    reference=json.loads((ROOT/sources[initial_state]['path']).read_text())
                    old_row=old_summary['episodes'][initial_state]
                    old_path=OLD_DATA/old_row['file']
                    if sha(old_path)!=old_row['file_sha256']:raise ValueError('Changed original demonstration file')
                    with np.load(old_path,allow_pickle=False) as z:old={k:z[k] for k in z.files}
                    obs,info=env.reset(seed=997+initial_state,options={'initial_state_id':initial_state})
                    check_original_frame(env,obs,old,0)
                    camera=camera_metadata(env)
                    initial_z=reference['initial']['bowl_xyz'][2]
                    if record(env,initial_z)!=reference['initial']:raise ValueError('Initial physical state differs from teacher')
                    observations={k:[obs[k].copy()] for k in ('state','agentview','wrist')}
                    actions=[];rewards=[];terminals=[];truncations=[]
                    for step,expected in enumerate(reference['trajectory'],1):
                        action=np.asarray(expected['action'],dtype=np.float32)
                        new,reward,terminal,truncated,info=env.step(action)
                        check_original_frame(env,new,old,step)
                        if (not np.array_equal(action,old['actions'][step-1]) or reward!=old['rewards'][step-1]
                                or terminal!=old['terminated'][step-1] or truncated!=old['truncated'][step-1]):
                            raise ValueError('Original actions, rewards or terminal flags changed')
                        actual=record(env,initial_z)
                        if (step!=expected['step'] or any(actual[k]!=expected[k] for k in actual)
                                or cabinet_contacts(env)!=expected['cabinet_contacts'] or reward!=expected['native_reward']
                                or (terminal or truncated)!=(step==len(reference['trajectory']))):
                            raise ValueError(f'Teacher replay drift at state {initial_state}, step {step}')
                        actions.append(action.copy());rewards.append(reward);terminals.append(terminal);truncations.append(truncated)
                        for k in observations:observations[k].append(new[k].copy())
                        state['physical_action_steps']+=1
                    arrays={k:np.stack(v) for k,v in observations.items()}
                    arrays.update(actions=np.stack(actions),rewards=np.asarray(rewards,dtype=np.float32),
                                  terminated=np.asarray(terminals,dtype=np.bool_),truncated=np.asarray(truncations,dtype=np.bool_))
                    validate_arrays(arrays)
                    hashes={k:array_hash(v) for k,v in arrays.items()}
                    row=dict(initial_state_id=initial_state,steps=len(actions),native_success=bool(terminals[-1]),
                             native_return=float(sum(rewards)),array_sha256=hashes,
                             source_trajectory_sha256=sources[initial_state]['sha256'],
                             original_dataset_file_sha256=old_row['file_sha256'],camera_metadata=camera)
                    destination=args.output/f'state{initial_state}.npz'
                    if repeat==0:
                        np.savez_compressed(destination,**arrays)
                        row.update(file=str(destination.name),file_sha256=sha(destination),bytes=destination.stat().st_size)
                        episodes.append(row)
                    else:
                        original=episodes[initial_state]
                        if hashes!=original['array_sha256'] or row['native_success']!=original['native_success'] or row['camera_metadata']!=original['camera_metadata']:
                            raise ValueError('Independent repeated observations/actions differ')
                        with np.load(destination,allow_pickle=False) as loaded:
                            validate_arrays(dict(loaded))
                            if any(not np.array_equal(loaded[k],arrays[k]) for k in KEYS):
                                raise ValueError('Stored arrays differ from independently replayed arrays')
                    state['completed'].append(dict(repeat=repeat,initial_state_id=initial_state,steps=len(actions),success=row['native_success']))
                    write_status();print(json.dumps(state['completed'][-1]),flush=True)
            finally:env.close()
        result=dict(protocol=protocol,episodes=episodes,unique_states=30,all_repeats_exact=True,
            all_original84_frames_exact=True,all_original_states_actions_rewards_exact=True,
            teacher_successes=sum(r['native_success'] for r in episodes),unique_teacher_transitions=sum(r['steps'] for r in episodes),
            collection_physical_action_steps=state['physical_action_steps'],ppo_transitions=0,
            storage_scope='single_host',independent_second_copy=False)
        (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        state.update(phase='complete',ended_at=time.time(),summary_sha256=sha(args.output/'summary.json'));write_status()
        print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','episodes')}),flush=True)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());write_status();raise


if __name__=='__main__':main()
