"""Six prespecified panels comparing identical BC initialization and PPO rates."""
import argparse
from pathlib import Path
from build_drawer_demo import compose
from rl_project.bc_lr_train import read,require
from rl_project.paths import ROOT


def panels(stage,cfg):
    """Validate the formal protocol and return six predetermined shared-BC learning-rate comparison panels."""
    control=(ROOT/cfg['control_runs']).parent
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703]
            and cfg['retained_steps']==[100352,501760],'Wrong formal replay protocol')
    result=[
        ('learning_rate','Same BC initialization: PPO learning-rate comparison',
         [('PPO lr 3e-4',control/'replay'),('PPO lr 3e-5',stage/'replay')]),
        ('bc_vs_low_lr','Ability retained after PPO with lower learning rate',
         [('Same BC only',control/'bc_deterministic/replay'),('PPO lr 3e-5',stage/'replay')]),
        ('progress','Same BC initialization and lower-rate PPO progress',
         [('BC only',control/'bc_deterministic/replay')]+[(f'{s:,} PPO steps',stage/'rollouts'/f'step{s}_deterministic') for s in cfg['retained_steps']]+[('1,003,520 PPO steps',stage/'replay')]),
    ]
    for step in cfg['retained_steps']:
        result.append((f'exploration_step{step}',f'Exploration replay: lower-rate PPO at {step:,} steps',
            [('Deterministic',stage/'rollouts'/f'step{step}_deterministic'),('Sampled',stage/'rollouts'/f'step{step}_sampled')]))
    result.append(('learning_rate_step100352','Same BC initialization: PPO rates at 100,352 steps',
        [('PPO lr 3e-4',control/'rollouts/step100352_deterministic'),('PPO lr 3e-5',stage/'rollouts/step100352_deterministic')]))
    return result


def main():
    """Compose all configured learning-rate panels from existing videos at seed701 and state30."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True);args=parser.parse_args()
    cfg=read(args.stage/'audit/summary.json')['config']
    for name,title,sources in panels(args.stage,cfg):
        compose(title,sources,30,args.stage/'demo'/f'{name}_state30.mp4',seed=701,task='place_bowl')


if __name__=='__main__':main()
