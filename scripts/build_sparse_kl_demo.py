"""Compose five prespecified sparse-KL drawer comparison and progress videos."""
import argparse
from pathlib import Path
from build_drawer_demo import compose


def main():
    """Compose five fixed-state sparse-KL reward, update-control, progress, and action-mode comparisons from existing videos."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--treatment',type=Path,required=True);args=p.parse_args()
    t=args.treatment;out=t/'demo';state=30
    for name,title,control,label in [
        ('reward','Reward ablation at fixed KL',Path('outputs/kl_drawer/formal'),'Shaped + KL'),
        ('kl','KL ablation at sparse reward',Path('outputs/native_5090_rebaseline/drawer_open_visual_sparse'),'Sparse, no KL target')]:
        compose(title,[(label,control/'replay'),('Sparse + KL',t/'replay')],state,out/f'{name}_state30.mp4')
    compose('Sparse + KL training progress',[(f'{step:,} steps',t/'rollouts'/f'step{step}_deterministic') for step in (100352,501760)]+[('1,003,520 steps',t/'replay')],state,out/'progress_state30.mp4')
    for step in (100352,501760):
        compose(f'Exploration replay at {step:,} steps', [('Deterministic',t/'rollouts'/f'step{step}_deterministic'),('Sampled',t/'rollouts'/f'step{step}_sampled')],state,out/f'exploration_step{step}_state30.mp4')


if __name__=='__main__':main()
