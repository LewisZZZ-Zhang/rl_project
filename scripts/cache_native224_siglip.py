"""Cache frozen SigLIP features and verify the same native224 online input path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from rl_project.paths import ROOT
from rl_project.siglip_resolution_train import load_encoder
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_train import encoder_weight_hash
from collect_bowl_demonstrations import array_hash


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--dataset',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    source=read(a.dataset/'summary.json');status=read(a.dataset/'status.json')
    if status['phase']!='complete' or status['summary_sha256']!=sha(a.dataset/'summary.json'):
        raise ValueError('Require complete native224 dataset')
    if (not source['all_repeats_exact'] or not source['all_original84_frames_exact'] or not source['all_original_states_actions_rewards_exact']
            or source['unique_states']!=30 or source['teacher_successes']!=29
            or source['protocol']['visual_protocol']['raw_shape']!=[3,224,224]
            or subprocess.check_output(['git','status','--porcelain']).strip()):
        raise ValueError('Require original paired data and clean Git')
    for name,digest in source['protocol']['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed native rendering source '+name)
    cfg=read(ROOT/'configs/native-5090/siglip-resolution/formal.json');encoder=load_encoder(cfg)
    before=encoder_weight_hash(encoder.model)
    # Hash buffers too: frozen parameters alone do not cover a changing running statistic.
    from rl_project.bc_initialize import tensor_hash
    buffers_before=tensor_hash(dict(encoder.model.named_buffers()))
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(dataset_summary_sha256=sha(a.dataset/'summary.json'),dataset_root=str(a.dataset.resolve().relative_to(ROOT)),
        visual_representation=cfg['visual_representation'],processor=encoder.processor.to_dict(),
        raw_visual_protocol=source['protocol']['visual_protocol'],
        normalization='Only RGB processor inside Native224Siglip; robot state is raw and normalized later by PPO/BC',
        source_sha256=sha(Path(__file__)),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        frozen_encoder_sha256=before,frozen_buffers_sha256=buffers_before,
        online_encoder='rl_project.siglip_resolution.Native224Siglip.encode_observations',
        feature_tolerance=0.,pixel_tolerance=0.,ppo_transitions=0,gradient_updates=0)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    state=dict(phase='running',pid=os.getpid(),started_at=time.time(),completed=0,physical_action_steps=0)
    def record():
        p=a.output/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(a.output/'status.json')
    record();rows=[];checks=[]
    try:
        for row in source['episodes']:
            path=a.dataset/row['file']
            if sha(path)!=row['file_sha256']:raise ValueError('Dataset pixels changed')
            with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
            count=len(data['state']);features={k:[] for k in ('agentview','wrist')}
            for start in range(0,count,256):
                batch={k:data[k][start:start+256] for k in ('state','agentview','wrist')}
                encoded=encoder.encode_observations(batch)
                if not np.array_equal(encoded['state'],batch['state']):raise ValueError('Encoder changed robot state')
                for key in features:features[key].append(encoded[key])
            arrays={k:np.concatenate(v) for k,v in features.items()}
            arrays.update({k:data[k] for k in ('state','actions','rewards','terminated','truncated')})
            for key in ('agentview','wrist'):
                if arrays[key].shape!=(count,3072) or arrays[key].dtype!=np.float32 or not np.isfinite(arrays[key]).all():
                    raise ValueError('Invalid frozen feature shape or values')
            out=a.output/row['file'];np.savez_compressed(out,**arrays)
            item=dict(initial_state_id=row['initial_state_id'],steps=row['steps'],native_success=row['native_success'],
                file=out.name,file_sha256=sha(out),bytes=out.stat().st_size,source_file_sha256=row['file_sha256'],
                array_sha256={k:array_hash(v) for k,v in arrays.items()})
            rows.append(item);state['completed']=len(rows);record()
        # Re-render entire fixed training trajectories, checking the online observation at selected times.
        # Include the retained failed teacher trajectory 28; never use validation data for this gate.
        env=Native224LadderEnv('place_bowl','train',250,True)
        try:
            for sid in (0,14,28):
                with np.load(a.dataset/f'state{sid}.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
                with np.load(a.output/f'state{sid}.npz',allow_pickle=False) as z:cached={k:z[k] for k in z.files}
                obs,_=env.reset(seed=997+sid,options={'initial_state_id':sid})
                sample={0,1,40,80,100,160,len(data['actions'])}
                for i in range(len(data['actions'])+1):
                    if i in sample:
                        if any(not np.array_equal(obs[k],data[k][i]) for k in obs):raise ValueError('Offline/online raw frame mismatch')
                        for batch_size in (1,4):
                            batch={k:np.repeat(v[None],batch_size,axis=0) for k,v in obs.items()}
                            encoded=encoder.encode_observations(batch)
                            for key in ('agentview','wrist'):
                                if not np.array_equal(encoded[key],np.repeat(cached[key][i:i+1],batch_size,axis=0)):
                                    raise ValueError('Offline/online cached feature mismatch')
                            checks.append(dict(initial_state_id=sid,observation_index=i,batch_size=batch_size,pixels_exact=True,features_exact=True))
                    if i==len(data['actions']):break
                    obs,reward,terminal,truncated,_=env.step(data['actions'][i]);state['physical_action_steps']+=1
                    if (reward!=data['rewards'][i] or terminal!=data['terminated'][i] or truncated!=data['truncated'][i]
                            or not np.array_equal(obs['state'],data['state'][i+1])):raise ValueError('Online physics changed')
        finally:env.close()
        after=encoder_weight_hash(encoder.model);buffers_after=tensor_hash(dict(encoder.model.named_buffers()))
        if before!=after or buffers_before!=buffers_after or encoder.model.training or any(p.requires_grad for p in encoder.model.parameters()):
            raise ValueError('Encoder changed while caching or replaying')
        selected=[r['initial_state_id'] for r in rows if r['native_success']]
        if selected!=[i for i in range(30) if i!=28] or sum(r['steps'] for r in rows if r['native_success'])!=6369:
            raise ValueError('Demonstration selection changed')
        result=dict(protocol=protocol,episodes=rows,selected_training_states=selected,selected_transitions=6369,
            all_repeats_exact=source['all_repeats_exact'],online_offline_checks=checks,
            encoder_unchanged=True,buffers_unchanged=True,encoder_calls=encoder.calls,encoded_images=encoder.images,
            physical_action_steps=state['physical_action_steps'],ppo_transitions=0,gradient_updates=0,
            storage_scope='single_host',independent_second_copy=False,
            note='This validates images and frozen features. Downstream policy normalization, action parity and checkpoint reload still need the training integration gate.')
        (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        state.update(phase='complete',ended_at=time.time(),summary_sha256=sha(a.output/'summary.json'));record()
        print(json.dumps(dict(cached_episodes=len(rows),selected_transitions=6369,online_checks=len(checks),frozen=True)),flush=True)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
