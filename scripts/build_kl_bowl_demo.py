"""Compose fixed seed 701 bowl comparisons using distance, not drawer opening."""
import argparse
from pathlib import Path
from build_drawer_demo import compose


def main():
    """Compose fixed seed701/state30 bowl panels for the requested budget, allowing at most one alternate intervention label."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', choices=['short', 'long'], required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--reward-comparison', action='store_true',
                        help='Label the KL-controlled reach/place versus grasp/clearance reward comparison')
    parser.add_argument('--vision-comparison', action='store_true',help='Label scratch CNN versus frozen SigLIP')
    parser.add_argument('--exploration-comparison', action='store_true',help='Label independent Gaussian versus gSDE')
    parser.add_argument('--action-mapping-comparison', action='store_true',help='Label hard-clip gSDE versus tanh gSDE')
    parser.add_argument('--resolution-comparison',action='store_true',help='Label SigLIP from 84 versus native 224 cameras')
    parser.add_argument('--grasp-pose-comparison',action='store_true',help='Label origin reach versus edge grasp pose')
    parser.add_argument('--curriculum-comparison',action='store_true',help='Label original resets versus training-only prefix curriculum')
    args = parser.parse_args()
    if sum([args.reward_comparison,args.vision_comparison,args.exploration_comparison,args.action_mapping_comparison,args.resolution_comparison,args.grasp_pose_comparison,args.curriculum_comparison]) > 1:
        parser.error('Choose one intervention label')
    steps = (20480, 102400, 200704) if args.budget == 'short' else (100352, 501760, 1003520)
    output = args.treatment / 'demo'
    labels = ('Reach/place reward', 'Grasp/clearance reward') if args.reward_comparison else ('No KL target', 'target_kl=0.02')
    if args.vision_comparison:
        labels = ('Scratch NatureCNN', 'Frozen SigLIP')
    if args.exploration_comparison:
        labels = ('Independent Gaussian', 'gSDE refresh=8')
    if args.action_mapping_comparison:
        labels = ('gSDE hard clip', 'gSDE tanh')
    if args.resolution_comparison:
        labels = ('SigLIP from 84', 'SigLIP native 224')
    if args.grasp_pose_comparison:
        labels = ('Origin reach + grasp/lift', 'Edge pose + grasp/lift')
    if args.curriculum_comparison:
        labels = ('Original training resets', 'Prefix curriculum; original eval')
    compose(f'Bowl placement  |  {args.budget} budget, fixed seed and state', [
        (labels[0], args.control / 'replay'), (labels[1], args.treatment / 'replay')],
        30, output / 'paired_state30.mp4', seed=701, task='place_bowl')
    compose(f'Bowl placement progress  |  {args.budget} budget', [
        (f'{steps[0]:,} steps', args.treatment / 'rollouts' / f'step{steps[0]}_deterministic'),
        (f'{steps[1]:,} steps', args.treatment / 'rollouts' / f'step{steps[1]}_deterministic'),
        (f'{steps[2]:,} steps', args.treatment / 'replay')],
        30, output / 'progress_state30.mp4', seed=701, task='place_bowl')
    if args.budget == 'long':
        for step in steps[:2]:
            compose(f'Exploration replay  |  Bowl placement at {step:,} steps', [
                ('Deterministic action', args.treatment / 'rollouts' / f'step{step}_deterministic'),
                ('Sampled action', args.treatment / 'rollouts' / f'step{step}_sampled')],
                30, output / f'exploration_step{step}_state30.mp4', seed=701, task='place_bowl')


if __name__ == '__main__':
    main()
