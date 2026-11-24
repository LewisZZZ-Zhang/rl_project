"""Replay the same prespecified actions through the unified RL visual path."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from rl_project.paths import ROOT
from rerender_official_shared_vision import sha,patched_xml

SOURCE=ROOT/'outputs/vfe_rollout_diagnostics_v1'
CHECKPOINT=ROOT/'outputs/vfe_bowl_shared_rl224_bs64_3ep_seed901/latest.pt'
LANGUAGE='put the black bowl in the top drawer of the cabinet'


def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def collect(out):
    from rl_project.shared_rl_vision import SharedRLVision
    from rl_project.siglip_resolution import Native224LadderEnv
    torch.set_num_threads(2)
    source=json.loads((SOURCE/'collection.json').read_text())
    assert source['complete'] and len(source['episodes'])==15
    assert source['protocol_sha256']==sha(SOURCE/'protocol.json')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(source=str(SOURCE),source_collection_sha256=sha(SOURCE/'collection.json'),
        checkpoint=str(CHECKPOINT),checkpoint_sha256=sha(CHECKPOINT),
        paired_comparison=True,selection='All original 15 trajectories; no selection based on scores or success',
        images='native224 upright RGB, existing frozen RL encoder with fixed batches of 8 images',
        source_script_sha256=sha(__file__),recorded_action_replay_steps=3750,
        environment_initialization_settling_actions=75,
        alignment='Replay original actions from original reset seeds; compare all simulator states and eight robot inputs before scoring',time=time.time())
    write(out/'protocol.json',protocol)
    vision=SharedRLVision();env=Native224LadderEnv('place_bowl','validation',250,True)
    rows=[]
    try:
      for episode in source['episodes']:
        path=SOURCE/episode['file'];assert sha(path)==episode['sha256']
        xml_path=SOURCE/(episode['name']+'.xml');assert sha(xml_path)==episode['xml_sha256']
        with np.load(path,allow_pickle=False) as z:
            native=z['simulator_states'];states=z['state'];success=z['success'];actions=z['actions']
        sid=episode['initial_state_id']
        env.reset(seed=10000+sid-30,options={'initial_state_id':sid})
        images=[]
        for i,native_state in enumerate(native):
            obs=env._observation()
            assert np.array_equal(obs['state'],states[i]), (episode['name'],i,'robot state mismatch')
            env.native._get_observations(force_update=True)
            assert np.array_equal(env.native.sim.get_state().flatten(),native_state), (episode['name'],i,'simulator state mismatch')
            assert bool(env.control.check_success())==bool(success[i])
            images.append(np.stack([obs['agentview'],obs['wrist']]))
            if i<len(actions):env.control.step(actions[i])
        images=np.stack(images);features=[]
        for first in range(0,len(images),4):
            chunk=images[first:first+4]
            tokens,_=vision.encode_images(chunk.reshape(-1,3,224,224))
            features.append(tokens.reshape(len(chunk),2,196,768))
        target=out/(episode['name']+'.pt')
        torch.save(dict(tokens=torch.cat(features),state=torch.from_numpy(states),
            images=torch.from_numpy(images.transpose(0,1,3,4,2)),success=torch.from_numpy(success)),target)
        row=dict(**episode,shared_cache_file=target.name,shared_cache_sha256=sha(target),
            replayed_state_and_success_match=True,simulator_and_robot_state_bitwise_equal=True)
        rows.append(row);print(json.dumps(row),flush=True)
    finally:env.close()
    assert sha(CHECKPOINT)==protocol['checkpoint_sha256']
    write(out/'collection.json',dict(complete=True,episodes=rows,protocol_sha256=sha(out/'protocol.json')))


def score(out):
    import av
    from PIL import Image,ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from vfe.model import ValueFunctionEstimator,VfeModelConfig
    from vfe.precision import configure_trainable_precision,forward_precision_context
    torch.set_num_threads(4)
    protocol=json.loads((out/'protocol.json').read_text());collection=json.loads((out/'collection.json').read_text())
    assert collection['complete'] and collection['protocol_sha256']==sha(out/'protocol.json')
    assert sha(CHECKPOINT)==protocol['checkpoint_sha256']
    target=out/'evaluation';target.mkdir(exist_ok=False)
    payload=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    model=ValueFunctionEstimator(VfeModelConfig.from_dict(payload['model_config']))
    configure_trainable_precision(model,enabled=True);model.load_state_dict(payload['model_state'],strict=True)
    model=model.to('cuda').eval().requires_grad_(False);del payload
    summaries=[];rows=[]
    with torch.inference_mode():
      for episode in collection['episodes']:
        path=out/episode['shared_cache_file'];assert sha(path)==episode['shared_cache_sha256']
        data=torch.load(path,weights_only=True);pred=[];n=len(data['state'])
        for first in range(0,n,8):
            features=data['tokens'][first:first+8].to('cuda');state=data['state'][first:first+8].to('cuda')
            with forward_precision_context('cuda',True):logits=model.forward_shared_visual_features(features,[LANGUAGE]*len(features),state)
            pred.extend((model.expected_value(logits.float())+1).cpu().tolist())
        p=np.asarray(pred);assert np.isfinite(p).all()
        success=data['success'].numpy();images=data['images'].numpy()
        row=dict(**episode,start=float(p[0]),end=float(p[-1]),maximum=float(p.max()),net_progress=float(p[-1]-p[0]),
            total_variation=float(np.abs(np.diff(p)).sum()),positive_delta_sum=float(np.maximum(np.diff(p),0).sum()),
            first_success_progress=None if episode['first_success'] is None else float(p[episode['first_success']]),
            pause_net_progress=float(p[100]-p[60]) if episode['mode']=='ppo_pause' else None)
        summaries.append(row)
        for i,value in enumerate(p):rows.append(dict(episode=episode['name'],frame=i,predicted_progress=float(value),native_success_eval_only=bool(success[i])))
        fig,ax=plt.subplots(figsize=(8,4));ax.plot(p,label='Shared RL vision VFE')
        ax.step(range(n),success.astype(float),where='post',alpha=.4,label='Native success (evaluation only)')
        if episode['mode']=='ppo_pause':ax.axvspan(60,100,alpha=.12,color='orange',label='Fixed action pause')
        ax.set(title=episode['name'],xlabel='Executed actions',ylabel='Score',ylim=(-.05,1.05));ax.legend();fig.tight_layout()
        fig.savefig(target/(episode['name']+'.png'),dpi=150);plt.close(fig)
        with av.open(str(target/(episode['name']+'.mp4')),'w') as container:
            stream=container.add_stream('libx264',rate=20);stream.width=512;stream.height=320;stream.pix_fmt='yuv420p';stream.options={'crf':'22'}
            for i,frame in enumerate(images):
                canvas=Image.new('RGB',(512,320),'white');draw=ImageDraw.Draw(canvas)
                draw.text((8,5),f"{episode['name']} | frame {i} | VFE {p[i]:.3f}",fill='black')
                draw.text((8,22),f"Native success (evaluation only): {bool(success[i])}",fill='black')
                for col,camera in enumerate(frame):canvas.paste(Image.fromarray(camera).resize((256,256)),(col*256,48))
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas),format='rgb24')):container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        print(json.dumps(row),flush=True)
    with (target/'predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert sha(CHECKPOINT)==protocol['checkpoint_sha256'] and len(rows)==15*251
    write(target/'summary.json',dict(complete=True,episodes=summaries,frames=len(rows),gradient_updates=0,
        no_rollout_progress_ground_truth=True,checkpoint_unchanged=True,protocol_sha256=sha(out/'protocol.json'),
        checkpoint_sha256=protocol['checkpoint_sha256'],source_script_sha256=sha(__file__),finished_at=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['collect','score']);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.stage=='collect':collect(args.output)
    else:score(args.output)
