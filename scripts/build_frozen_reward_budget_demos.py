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
from rl_project.frozen_reward_budget_train import validate_config


from build_frozen_bc_demos import compose


def main():
    """Compose prespecified short/long-budget and learning-stage comparisons for the first seed."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--finish',type=Path,required=True)
    ap.add_argument('--progress',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.stage/'audit/summary.json')['config'];validate_config(cfg);seed=cfg['seeds'][0];replays=a.finish/f'replays_seed{seed}';vr=read(replays/'verification.json');mid=read(a.progress/'verification.json')
    require(vr['passed'] and mid['passed'] and mid['seed']==seed,'Incomplete source replays');a.output.mkdir(parents=True,exist_ok=False)
    def final(kind,mode,label):
        """Bind a final-policy clip to its actual model, trace and video hashes."""
        model=next(r for r in vr['models'] if r['kind']==kind)['model_sha256'];stem=f'{kind}_{mode}_state30_repeat0'
        record=next(r for r in vr['episodes'] if r['kind']==kind and r['mode']==mode and r['repeat']==0 and r['initial_state_id']==30)
        video=next(r for r in vr['videos'] if r['kind']==kind and r['mode']==mode and r['initial_state_id']==30)
        require(sha(replays/(stem+'.json'))==record['trace_sha256'] and sha(replays/(stem+'.mp4'))==video['sha256'],'Final source changed')
        return label,replays/(stem+'.mp4'),replays/(stem+'.json'),model
    def intermediate(step,mode,label):
        """Resolve a retained or post-update boundary clip with verified provenance."""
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
    for step in sorted([*cfg['retained_steps'],cfg['budget_extension']['prefix_steps']]):
        specs.append((f'actions_{step}',f'Same {step:,}-step policy: action modes',[
            intermediate(step,'deterministic','Deterministic'),intermediate(step,'sampled','Sampled | fixed RNG')]))
    parent_root=ROOT/'outputs/frozen_reward'/('engineering_finish_v1' if cfg['engineering_smoke'] else 'formal_finish')/f'replays_seed{seed}'
    parent=read(parent_root/'verification.json');parent_run=ROOT/cfg['budget_extension']['prefix_runs']/f'seed{seed}'
    require(parent['passed'] and parent['seed']==seed and parent['visual_input_contract']==cfg['visual_input_contract'],'Invalid short-budget reference')
    parent_model=next(r for r in parent['models'] if r['kind']=='ppo')
    require(parent_model['model_sha256']==sha(parent_run/'final_model.zip')
        and parent_model['normalization_sha256']==sha(parent_run/'final_vecnormalize.pkl'),'Historical short-budget model changed')
    for mode in ('deterministic','sampled'):
        stem=f'ppo_{mode}_state30_repeat0'
        record=next(r for r in parent['episodes'] if r['kind']=='ppo' and r['mode']==mode and r['repeat']==0 and r['initial_state_id']==30)
        video=next(r for r in parent['videos'] if r['kind']=='ppo' and r['mode']==mode and r['initial_state_id']==30)
        require(sha(parent_root/(stem+'.json'))==record['trace_sha256'] and sha(parent_root/(stem+'.mp4'))==video['sha256'],'Historical short-budget media changed')
        reference=('Short budget | same sparse reward',parent_root/(stem+'.mp4'),parent_root/(stem+'.json'),parent_model['model_sha256'])
        specs.append((f'budget_{mode}',f'Same initialization and reward: budget comparison ({mode})',[
            reference,final('ppo',mode,'Double budget | same sparse reward')]))
    results=[dict(name=name,**compose(title,clips,a.output/(name+'_state30.mp4'),seed)) for name,title,clips in specs]
    (a.output/'index.json').write_text(json.dumps(dict(passed=True,seed=seed,initial_state_id=30,demos=results,source_sha256=sha(Path(__file__)),
        compose_source_sha256=sha(ROOT/'scripts/build_frozen_bc_demos.py'),
        historical_replay_verification=str((parent_root/'verification.json').relative_to(ROOT)),
        historical_replay_verification_sha256=sha(parent_root/'verification.json')),indent=2)+'\n')
    print(json.dumps(dict(demos=len(results),passed=True)))


if __name__=='__main__':main()
