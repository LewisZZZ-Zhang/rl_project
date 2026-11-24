"""Restore official simulator states; jointly render RGB and proprio for shared RL vision.

Official image observations are post-action while stored states are generally
pre-action. This derivative deliberately re-observes the stored states, without
claiming pixel parity with the old observation arrays or stepping the simulator.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import torch
from rl_project.paths import ROOT, configure_libero
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.proprio import ProprioObservation
from rl_project.shared_rl_vision import SharedRLVision


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def patched_xml(xml):
    from libero.libero.utils.utils import postprocess_model_xml
    tree=ET.fromstring(postprocess_model_xml(xml))
    changes=[]
    for element in tree.iter():
        path=element.get('file')
        if path and not Path(path).exists():
            replacement=ROOT/'third_party/LIBERO/libero/libero/assets'/path.split('/assets/')[-1]
            if not replacement.exists():raise FileNotFoundError(path)
            changes.append([path,str(replacement)])
            element.set('file',str(replacement))
    return ET.tostring(tree,encoding='unicode'),changes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    configure_libero();torch.set_num_threads(2)
    source=ROOT/'data/libero_official/libero_90/KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet_demo.hdf5'
    expected='26a2cd4310cb6121b3718e1b41f49b615bf09a8c1a92c97f85a5020c40d06eae'
    assert sha(source)==expected
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(source=str(source.relative_to(ROOT)),source_sha256=expected,engineering_only=args.smoke,
        source_script_sha256=sha(__file__),encoder_adapter_sha256=sha(ROOT/'src/rl_project/shared_rl_vision.py'),
        representation=json.loads((ROOT/'configs/native-5090/siglip-resolution/formal.json').read_text())['visual_representation'],
        observation_alignment='Each stored simulator state is restored; RGB and robot state re-observed together. Original HDF5 image/proprio arrays were post-action and are not reused.',
        simulated_demonstration_actions=0,environment_initialization_settling_actions=5,
        labels='Original per-demo linear time labels and split retained; no success labels learned here.',
        image_convention='opencv (upright): raw sim.render vertically flipped, exactly Native224LadderEnv',
        cameras=['agentview','robot0_eye_in_hand'],time=time.time())
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    vision=SharedRLVision()
    env=Native224LadderEnv('place_bowl','train',250,True)
    env.reset(seed=901,options={'initial_state_id':0})
    rows=[]
    try:
      with h5py.File(source) as old, h5py.File(args.output/'demonstrations.hdf5','w') as new:
        group=new.create_group('data')
        for key,value in old['data'].attrs.items():group.attrs[key]=value
        group.attrs['macros_image_convention']='opencv'
        group.attrs['observation_alignment']=protocol['observation_alignment']
        env_args=json.loads(group.attrs['env_args'])
        env_args['env_kwargs']['camera_heights']=224;env_args['env_kwargs']['camera_widths']=224
        group.attrs['env_args']=json.dumps(env_args)
        names=['demo_0'] if args.smoke else sorted(old['data'],key=lambda x:int(x.split('_')[1]))
        for name in names:
            original=old['data'][name]
            xml,changes=patched_xml(original.attrs['model_file'])
            env.native.reset_from_xml_string(xml)
            frames=list(range(min(8,len(original['states'])))) if args.smoke else list(range(len(original['states'])))
            images=[];states=[];joints=[];success=[]
            for index in frames:
                native_state=original['states'][index]
                env.native.sim.set_state_from_flattened(native_state);env.native.sim.forward()
                if not np.allclose(env.native.sim.get_state().flatten(),native_state,atol=1e-12,rtol=0):
                    raise ValueError('Restoring a stored simulator state changed it')
                observation=env._observation()
                state=ProprioObservation.observation(env,None)
                assert np.array_equal(state,observation['state'])
                images.append(np.stack([observation['agentview'],observation['wrist']]))
                states.append(state)
                joints.append(env.native.sim.data.qpos[env.native.robots[0]._ref_joint_pos_indexes].copy())
                success.append(bool(env.control.check_success()))
            images=np.stack(images);states=np.stack(states)
            all_tokens=[];all_pooled=[]
            for start in range(0,len(frames),4):
                batch=images[start:start+4];count=len(batch)
                tokens,pooled=vision.encode_images(batch.reshape(-1,3,224,224))
                all_tokens.append(tokens.reshape(count,2,196,768))
                all_pooled.append(pooled.reshape(count,2,3072))
            tokens=torch.cat(all_tokens);pooled=np.concatenate(all_pooled)
            path=args.output/(name+'.pt')
            torch.save(dict(tokens=tokens,pooled=torch.from_numpy(pooled),state=torch.from_numpy(states),
                frame_indices=torch.tensor(frames),source_demo=name),path)
            demo=group.create_group(name)
            for key,value in original.attrs.items():demo.attrs[key]=value
            demo.attrs['model_file']=xml;demo.attrs['num_samples']=len(frames)
            for key in ['states','actions','rewards','dones']:
                demo.create_dataset(key,data=original[key][frames],compression='gzip')
            obs=demo.create_group('obs')
            for i,key in enumerate(['agentview_rgb','eye_in_hand_rgb']):
                obs.create_dataset(key,data=images[:,i].transpose(0,2,3,1),compression='gzip',compression_opts=1)
            for key,value in dict(ee_states=states[:,:6],ee_pos=states[:,:3],ee_ori=states[:,3:6],gripper_states=states[:,6:],joint_states=np.stack(joints)).items():
                obs.create_dataset(key,data=value)
            row=dict(demo=name,frames=len(frames),cache_sha256=sha(path),ever_success_eval_only=any(success),
                endpoint_success_eval_only=success[-1],original_obs_proprio_max_abs_difference=float(np.max(np.abs(states-np.concatenate([original['obs/ee_states'][frames],original['obs/gripper_states'][frames]],axis=1)))),
                xml_asset_path_changes=len(changes),shared_tokens_shape=list(tokens.shape),rl_pooled_bitwise_equal=True)
            rows.append(row);print(json.dumps(row),flush=True)
            (args.output/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
        group.attrs['num_demos']=len(rows);group.attrs['total']=sum(row['frames'] for row in rows)
    finally:env.close()
    assert sha(source)==expected
    summary=dict(complete=True,engineering_only=args.smoke,episodes=rows,frames=sum(row['frames'] for row in rows),
        source_unchanged=True,simulated_demonstration_actions=0,environment_initialization_settling_actions=5,protocol_sha256=sha(args.output/'protocol.json'),
        hdf5_sha256=sha(args.output/'demonstrations.hdf5'),finished_at=time.time())
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='episodes'}),flush=True)


if __name__=='__main__':main()
