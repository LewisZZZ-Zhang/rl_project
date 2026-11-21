"""Four-way and learning-progress videos with prespecified first seed/state30."""
import argparse
from pathlib import Path
from build_drawer_demo import compose
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,require


def main():
    """Compose fixed-seed state30 auxiliary-BC, matched-supervision, and action-mode panels from existing replays."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--continued',type=Path,required=True);p.add_argument('--bc-deterministic',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=read(args.stage/'audit/summary.json')['config'];seed=cfg['seeds'][0]
    require(seed==(997 if cfg['engineering_smoke'] else 701),'Unexpected predetermined seed')
    parent=ROOT/'outputs/bc_learning_rate'/('libero_preflight' if cfg['engineering_smoke'] else 'formal')
    def panel(name,title,clips):
        """Compose one named state30 panel using the predetermined seed and existing clip directories."""
        compose(title,clips,30,args.output/f'{name}_state30.mp4',seed=seed,task='place_bowl')
    panel('four_conditions','Shared initialization: PPO and continued imitation',[
        ('Initial BC',args.bc_deterministic),('PPO only, lr 3e-5',parent/'replay'),
        ('PPO + 0.1 BC',args.stage/'replay'),('Matched BC continuation',args.continued/'replay')])
    panel('matched_supervision','Matched demonstration batches: online PPO contribution',[
        ('PPO + 0.1 BC',args.stage/'replay'),('BC only; frozen normalization',args.continued/'replay')])
    panel('continued_bc_exploration','Same continued-BC policy: deterministic and sampled actions',[
        ('Deterministic',args.continued/'replay'),('Sampled',args.continued/'replay_sampled')])


if __name__=='__main__':main()
