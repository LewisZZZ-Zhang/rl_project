"""Prespecified comparisons from frozen-vision replays; displayed frames are not policy inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from contextlib import ExitStack
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.paths import ROOT


def compose(title,clips,output,seed):
    width,height=480,360;heading=ImageFont.truetype('DejaVuSans.ttf',20);label=ImageFont.truetype('DejaVuSans.ttf',16)
    require(not output.exists(),'Demo already exists');sources=[];initials=[]
    with ExitStack() as stack:
        opened=[]
        for name,video,trace,model_hash in clips:
            d=read(trace);rows=d['trajectory'];initials.append(d['initial'])
            reader=stack.enter_context(imageio.get_reader(video));frames=imageio_ffmpeg.count_frames_and_secs(str(video))[0]
            require(frames==len(rows)+1 and reader.get_meta_data()['fps']==20,'Source video timing differs')
            require([r['step'] for r in rows]==list(range(1,len(rows)+1)),'Trace timing differs')
            opened.append((name,reader,d));sources.append(dict(label=name,video=str(video.resolve().relative_to(ROOT)),video_sha256=sha(video),
                trace=str(trace.resolve().relative_to(ROOT)),trace_sha256=sha(trace),model_sha256=model_hash,frames=frames,success=bool(rows[-1]['is_success'])))
        require(all(x==initials[0] for x in initials),'Initial measured physical states differ')
        count=max(s['frames'] for s in sources);last=[None]*len(clips);output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix('.partial.mp4')
        with imageio.get_writer(tmp,fps=20,macro_block_size=1,ffmpeg_params=['-threads','2']) as writer:
            for step in range(count):
                canvas=Image.new('RGB',(width*len(clips),height+128),'#16202a');draw=ImageDraw.Draw(canvas)
                draw.text((12,5),title,font=heading);draw.text((12,34),f'Place bowl | seed {seed} | original validation state 30 | 20 Hz',font=label)
                for i,(name,reader,d) in enumerate(opened):
                    n=len(d['trajectory']);at=min(step,n)
                    if step<=n:last[i]=Image.fromarray(reader.get_next_data()).resize((width,height),Image.Resampling.LANCZOS)
                    canvas.paste(last[i],(width*i,86));draw.text((width*i+12,60),name,font=label)
                    if at==0:gap=d['initial']['bowl_target_distance'];status='INITIAL'
                    else:
                        r=d['trajectory'][at-1];gap=r['goal_gap'];status='SUCCESS' if r['is_success'] else ('TIME LIMIT' if at==n else '')
                    draw.text((width*i+12,height+96),f'Step {at:3d} | gap {100*gap:.1f} cm | {status}',font=label)
                writer.append_data(np.asarray(canvas))
        require(imageio_ffmpeg.count_frames_and_secs(str(tmp))[0]==count,'Demo frame mismatch');tmp.replace(output)
    result=dict(title=title,seed=seed,initial_state_id=30,frames=count,fps=20,sources=sources,sha256=sha(output),
        initial_physical_measurements_equal=True,policy_raw_shape=[3,224,224],display_panel_shape=[360,480],
        note='Panels resize display videos only. The recorded policies used native224 plus the shared frozen encoder. No claim of useful exploration from motion alone.')
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--finish',type=Path,required=True)
    ap.add_argument('--progress',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.stage/'audit/summary.json')['config'];seed=cfg['seeds'][0];replays=a.finish/f'replays_seed{seed}';vr=read(replays/'verification.json');mid=read(a.progress/'verification.json')
    require(vr['passed'] and mid['passed'] and mid['seed']==seed,'Incomplete source replays');a.output.mkdir(parents=True,exist_ok=False)
    def final(kind,mode,label):
        model=next(r for r in vr['models'] if r['kind']==kind)['model_sha256'];stem=f'{kind}_{mode}_state30_repeat0'
        record=next(r for r in vr['episodes'] if r['kind']==kind and r['mode']==mode and r['repeat']==0 and r['initial_state_id']==30)
        video=next(r for r in vr['videos'] if r['kind']==kind and r['mode']==mode and r['initial_state_id']==30)
        require(sha(replays/(stem+'.json'))==record['trace_sha256'] and sha(replays/(stem+'.mp4'))==video['sha256'],'Final source changed')
        return label,replays/(stem+'.mp4'),replays/(stem+'.json'),model
    def intermediate(step,mode,label):
        r=next(r for r in mid['episodes'] if r['checkpoint_step']==step and r['mode']==mode and r['initial_state_id']==30)
        require(sha(a.progress/r['trace_file'])==r['trace_sha256'] and sha(a.progress/r['video_file'])==r['video_sha256'],'Intermediate source changed')
        return label,a.progress/r['video_file'],a.progress/r['trace_file'],r['model_sha256']
    bc=final('bc','deterministic','Initial BC');ppo=final('ppo','deterministic','PPO + BC final');pure=final('pure_bc','deterministic','Matched pure BC')
    specs=[('bc_to_ppo','BC initialization and online learning',[bc,ppo]),('matched_supervision','Equal demonstration exposure',[ppo,pure]),
        ('bc_to_pure','Initial and continued imitation',[bc,pure]),
        ('progress','Fixed checkpoint learning progression',[bc,*[intermediate(s,'deterministic',f'{s:,} pre-update') for s in cfg['retained_steps']],ppo]),
        ('final_actions','Same final policy: deterministic vs sampled',[ppo,final('ppo','sampled','Sampled | fixed RNG')])]
    # For formal runs the progress panel uses representative early/middle snapshots to keep labels legible.
    if len(cfg['retained_steps'])>1:
        specs[3]=('progress','Fixed checkpoint learning progression',[bc,intermediate(cfg['retained_steps'][1],'deterministic',f"{cfg['retained_steps'][1]:,} pre-update"),ppo])
    for step in cfg['retained_steps']:
        specs.append((f'actions_{step}',f'Same {step:,}-step policy: action modes',[
            intermediate(step,'deterministic','Deterministic'),intermediate(step,'sampled','Sampled | fixed RNG')]))
    results=[dict(name=name,**compose(title,clips,a.output/(name+'_state30.mp4'),seed)) for name,title,clips in specs]
    (a.output/'index.json').write_text(json.dumps(dict(passed=True,seed=seed,initial_state_id=30,demos=results,source_sha256=sha(Path(__file__))),indent=2)+'\n')
    print(json.dumps(dict(demos=len(results),passed=True)))


if __name__=='__main__':main()
