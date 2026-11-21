"""Fixed first-seed/state budget comparison, training progress and exploration panels."""
import argparse
from pathlib import Path
from build_drawer_demo import compose
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,require


def panels(stage,continued,cfg):
    """Validate formal budget selection and return eight fixed panels with explicit pre/post-update checkpoint labels."""
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703]
        and cfg['steps']==2007040 and cfg['retained_steps']==[100352,501760,1505280], 'Unexpected formal budget panel selection')
    bc=ROOT/'outputs/bc_initialization/formal/bc_deterministic/replay'
    parent=ROOT/'outputs/aux_bc/formal';old_pure=ROOT/'outputs/aux_bc/continued_bc'
    result=[
        ('four_conditions','Same method: short and doubled budgets with matched supervision',[
            ('Short PPO + BC',parent/'replay'),('Doubled PPO + BC',stage/'replay'),
            ('Short matched BC',old_pure/'replay'),('Long matched BC',continued/'replay')]),
        ('matched_supervision','Full long-budget demonstration exposure matched',[
            ('Long PPO + BC',stage/'replay'),('Long pure BC; frozen normalization',continued/'replay')]),
        ('continued_bc_exploration','Same continued-BC policy: deterministic and sampled actions',[
            ('Deterministic',continued/'replay'),('Sampled',continued/'replay_sampled')]),
        ('progress','Shared BC initializer and longer PPO + BC training',[
            ('Initial BC',bc),('501,760 steps; before update',stage/'rollouts/step501760_deterministic'),
            ('1,003,520 steps; after update',parent/'replay'),('2,007,040 steps; after update',stage/'replay')]),
        ('extension','Behavior across the extended interaction budget',[
            ('1,003,520 steps; after update',parent/'replay'),('1,505,280 steps; before update',stage/'rollouts/step1505280_deterministic'),
            ('2,007,040 steps; after update',stage/'replay')]),
    ]
    for step in cfg['retained_steps']:
        result.append((f'exploration_step{step}',f'Exploration at {step:,} steps; before PPO update',[
            ('Deterministic',stage/'rollouts'/f'step{step}_deterministic'),('Sampled',stage/'rollouts'/f'step{step}_sampled')]))
    return result


def main():
    """Compose the eight formal budget-comparison panels from existing videos at seed701 and state30."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--continued',type=Path,required=True);args=parser.parse_args()
    cfg=read(args.stage/'audit/summary.json')['config']
    for name,title,clips in panels(args.stage,args.continued,cfg):
        compose(title,clips,30,args.stage/'demo'/f'{name}_state30.mp4',seed=701,task='place_bowl')


if __name__=='__main__':main()
