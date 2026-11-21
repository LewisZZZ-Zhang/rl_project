"""Prespecified method16 four-condition, progress and exploration panels."""
import argparse
from pathlib import Path
from build_drawer_demo import compose
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,require


def panels(stage,continued,cfg):
    """Validate formal selection and return seven fixed auxiliary-BC comparison, progress, and action-mode panels."""
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703]
        and cfg['retained_steps']==[100352,501760],'Require frozen formal panel selection')
    bc=ROOT/'outputs/bc_initialization/formal/bc_deterministic/replay'
    parent=ROOT/'outputs/bc_learning_rate/formal'
    result=[
        ('four_conditions','Shared initialization: PPO and continued imitation',[
            ('Initial BC',bc),('PPO only, lr 3e-5',parent/'replay'),('PPO + 0.1 BC',stage/'replay'),('Matched BC continuation',continued/'replay')]),
        ('matched_supervision','Matched demonstration batches: online PPO contribution',[
            ('PPO + 0.1 BC',stage/'replay'),('BC only; frozen normalization',continued/'replay')]),
        ('continued_bc_exploration','Exploration replay of the continued-BC policy',[
            ('Deterministic',continued/'replay'),('Sampled',continued/'replay_sampled')]),
        ('progress','Shared BC initialization and PPO + BC training progress',[
            ('Initial BC',bc),('100,352 PPO steps',stage/'rollouts/step100352_deterministic'),
            ('501,760 PPO steps',stage/'rollouts/step501760_deterministic'),('1,003,520 PPO steps',stage/'replay')]),
    ]
    for step in cfg['retained_steps']:
        result.append((f'exploration_step{step}',f'Exploration replay at {step:,} PPO steps',[
            ('Deterministic',stage/'rollouts'/f'step{step}_deterministic'),('Sampled',stage/'rollouts'/f'step{step}_sampled')]))
    result.append(('auxiliary_step100352','Adding BC at the same early PPO budget',[
        ('PPO only, lr 3e-5',parent/'rollouts/step100352_deterministic'),('PPO + 0.1 BC',stage/'rollouts/step100352_deterministic')]))
    return result


def main():
    """Compose the seven formal auxiliary-BC panels from existing videos at seed701 and state30."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--continued',type=Path,required=True);args=parser.parse_args()
    cfg=read(args.stage/'audit/summary.json')['config']
    for name,title,clips in panels(args.stage,args.continued,cfg):
        compose(title,clips,30,args.stage/'demo'/f'{name}_state30.mp4',seed=701,task='place_bowl')


if __name__=='__main__':main()
