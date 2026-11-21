"""Prespecified BC-only, PPO progress and stochastic exploration panels."""
import argparse
import json
from pathlib import Path
from build_drawer_demo import compose
from rl_project.paths import ROOT


def main():
    """Compose fixed-first-seed, state30 BC/PPO and learning-progress panels from existing replay videos."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--bc-deterministic',type=Path);p.add_argument('--bc-sampled',type=Path);args=p.parse_args()
    t=args.stage;cfg=json.loads((t/'audit/summary.json').read_text())['config'];seed=cfg['seeds'][0]
    bc=args.bc_deterministic or t/'bc_deterministic/replay';sampled=args.bc_sampled or t/'bc_sampled/replay'
    output=t/'demo'
    def panel(name,title,clips):
        """Compose one named panel at state30 using the predetermined seed and selected existing clips."""
        compose(title,clips,30,output/f'{name}_state30.mp4',seed=seed,task='place_bowl')
    if not cfg['engineering_smoke']:
        control=(ROOT/cfg['control_runs']).parent/'replay'
        panel('scratch_vs_bc_ppo','Initialization comparison at fixed PPO budget',[('From-scratch PPO',control),('BC-initialized PPO',t/'replay')])
    panel('bc_vs_bc_ppo','PPO contribution after supervised initialization',[('BC only: 10,000 updates',bc),('After PPO',t/'replay')])
    clips=[('BC only',bc)]+[(f'{step:,} PPO steps',t/'rollouts'/f'step{step}_deterministic') for step in cfg['retained_steps']]+[(f"{cfg['steps']:,} PPO steps",t/'replay')]
    panel('progress','BC initialization and subsequent PPO progress',clips)
    panel('exploration_bc','Exploration replay of the same BC-only policy',[('Deterministic',bc),('Sampled',sampled)])
    for step in cfg['retained_steps']:
        panel(f'exploration_step{step}',f'Exploration replay at {step:,} PPO steps',
            [('Deterministic',t/'rollouts'/f'step{step}_deterministic'),('Sampled',t/'rollouts'/f'step{step}_sampled')])


if __name__=='__main__':main()
