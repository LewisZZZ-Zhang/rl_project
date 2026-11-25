"""Sample intermediate observations uniformly within two time strata, never infer labels from time."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha
from rl_project.learned_progress_env import FixedHorizonProgressEnv
from rl_project.shared_rl_vision import SharedRLVision

SOURCE=ROOT/'outputs/completion_blind_training_v1'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    for folder in ['public','private','cache']:(a.output/folder).mkdir()
    torch.set_num_threads(2)
    summary=json.loads((SOURCE/'summary.json').read_text());assert summary['complete']
    for file,key in [('private/mapping.json','private_mapping_sha256'),('private/records.json','private_records_sha256'),('public/items.json','public_items_sha256')]:assert sha(SOURCE/file)==summary[key]
    source_mapping=json.loads((SOURCE/'private/mapping.json').read_text())
    records={r['clip_id']:r for r in json.loads((SOURCE/'private/records.json').read_text())}
    source_public={r['clip_id']:r for r in json.loads((SOURCE/'public/items.json').read_text())}
    if a.smoke:source_mapping=source_mapping[:2]
    rng=np.random.default_rng(2026112601);order=np.random.default_rng(2026112602).permutation(len(source_mapping)*2)
    planned=[]
    for index,item in enumerate(source_mapping):
        frames=[2,6] if a.smoke else [int(rng.integers(1,125)),int(rng.integers(125,250))]
        for offset,frame in enumerate(frames):
            planned.append(dict(clip_id=f'F{int(order[2*index+offset]):03d}',source_clip_id=item['clip_id'],frame=frame,
                initial_state_id=item['initial_state_id'],label_split=item['label_split'],reset_seed=item['reset_seed']))
    write(a.output/'private/mapping.json',planned)
    horizon=8 if a.smoke else 250
    write(a.output/'protocol.json',dict(engineering_only=a.smoke,task='put the black bowl in the top drawer of the cabinet',
        source_summary_sha256=sha(SOURCE/'summary.json'),source_sha256=sha(__file__),frames=len(planned),replay_episodes=len(source_mapping),
        replay_action_steps=horizon*len(source_mapping),reset_settling_steps=5*len(source_mapping),
        sampling='One uniformly random frame from1..124 and one from125..249 per source episode; no score/outcome selection',
        sampling_seed=2026112601,blind_id_seed=2026112602,labels='Not assigned; visual weak labels complete/incomplete/uncertain to be frozen before audits',
        target='Current completion at sampled observation, not progress or ever-success; time is not a label',
        split='Inherit grouped initial-state train0..23 / validation24..29; no30..49',
        native_success_queried=False,vfe_scored=False,gradient_updates=0,
        limitation='Same source episodes, correlated frames; validation already used in earlier diagnostic iteration, not pristine test',started_at=time.time()))
    env=FixedHorizonProgressEnv(horizon=horizon);vision=SharedRLVision();public=[];cache_records=[]
    try:
        for number,source in enumerate(source_mapping):
            source_name=source['clip_id'];path=SOURCE/'private'/f'{source_name}.npz'
            assert sha(path)==records[source_name]['trace_sha256']
            with np.load(path,allow_pickle=False) as z:actions=z['actions'];states=z['state'];native=z['simulator_states']
            selected=[r for r in planned if r['source_clip_id']==source_name]
            needed={t for r in selected for t in [max(0,r['frame']-40),max(0,r['frame']-20),r['frame']]}
            snapshots={};obs,_=env.reset(seed=source['reset_seed'],options={'initial_state_id':source['initial_state_id']})
            for step in range(horizon+1):
                assert np.array_equal(obs['state'],states[step]),(source_name,step,'robot')
                assert np.array_equal(env.native.sim.get_state().flatten(),native[step]),(source_name,step,'simulator')
                if step in needed:snapshots[step]=np.stack([obs['agentview'],obs['wrist']])
                if step==horizon:break
                obs,reward,done,truncated,info=env.step(actions[step])
                assert reward==0 and done==(step+1==horizon) and not truncated and info=={}
            if not a.smoke:
                endpoint=SOURCE/'public'/source_public[source_name]['endpoint']
                assert sha(endpoint)==source_public[source_name]['endpoint_sha256']
                display=np.concatenate([obs[k].transpose(1,2,0) for k in ['agentview','wrist']],axis=1)
                assert np.array_equal(display,np.asarray(Image.open(endpoint)))
            for row in selected:
                name=row['clip_id'];frame=row['frame'];images=snapshots[frame]
                endpoint=a.output/'public'/f'{name}_observation.png'
                Image.fromarray(np.concatenate([x.transpose(1,2,0) for x in images],axis=1)).save(endpoint)
                times=[max(0,frame-40),max(0,frame-20),frame]
                canvas=Image.new('RGB',(672,480),'white');draw=ImageDraw.Draw(canvas)
                draw.text((6,5),name+' | agent view (top), wrist (bottom) | label final column only',fill='black')
                for col,t in enumerate(times):
                    for camera in range(2):canvas.paste(Image.fromarray(snapshots[t][camera].transpose(1,2,0)),(224*col,32+224*camera))
                context=a.output/'public'/f'{name}_context.png';canvas.save(context)
                tokens,pooled=vision.encode_images(images);cache=a.output/'cache'/f'{name}.pt'
                torch.save(dict(tokens=tokens,pooled=torch.from_numpy(pooled),state=torch.from_numpy(states[frame].copy())),cache)
                public.append(dict(clip_id=name,observation=endpoint.name,context=context.name,observation_sha256=sha(endpoint),context_sha256=sha(context)))
                cache_records.append(dict(clip_id=name,cache_sha256=sha(cache),source_trace_sha256=sha(path),source_episode_replay_bitwise_equal=True))
            write(a.output/'public/items.json',sorted(public,key=lambda r:r['clip_id']));write(a.output/'private/records.json',cache_records)
            if (number+1)%10==0 or a.smoke:print(json.dumps(dict(source_episodes_replayed=number+1,observations=len(public),outcome_queries=0)),flush=True)
    finally:env.close()
    public=sorted(public,key=lambda r:r['clip_id']);sheets=[]
    for first in range(0,len(public),6):
        canvas=Image.new('RGB',(896,756),'white');draw=ImageDraw.Draw(canvas)
        for index,item in enumerate(public[first:first+6]):
            x=(index%2)*448;y=(index//2)*252;draw.text((x+6,y+6),item['clip_id'],fill='black')
            with Image.open(a.output/'public'/item['observation']) as im:canvas.paste(im,(x,y+28))
        name=f'observations_{first//6:02d}.png';canvas.save(a.output/'public'/name);sheets.append(name)
    write(a.output/'summary.json',dict(complete=True,engineering_only=a.smoke,frames=len(public),source_episodes=len(source_mapping),
        source_replay_bitwise_equal=True,oracle_labels_collected=False,gradient_updates=0,
        protocol_sha256=sha(a.output/'protocol.json'),public_items_sha256=sha(a.output/'public/items.json'),
        private_mapping_sha256=sha(a.output/'private/mapping.json'),private_records_sha256=sha(a.output/'private/records.json'),
        contact_sheets=sheets,finished_at=time.time()))
    print(json.dumps(dict(complete=True,observations=len(public),oracle_labels_collected=False)),flush=True)

if __name__=='__main__':main()
