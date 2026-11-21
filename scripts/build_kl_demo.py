"""Compose all three seed comparisons, including supplementary remaining-seed coverage."""
import argparse
from pathlib import Path
from build_drawer_demo import compose


def main():
    """Compose state30 KL comparisons for the predefined first seed and explicitly labeled supplementary seed coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for seed in (601, 602, 603):
        suffix = Path('replay') if seed == 601 else Path(f'additional_replay/seed{seed}')
        selection = 'Prespecified seed' if seed == 601 else 'Supplementary seed coverage'
        compose(f'PPO update control  |  {selection}', [
            ('No KL target', args.control / suffix),
            ('target_kl=0.02', args.treatment / suffix)], 30,
            args.output / f'paired_seed{seed}_state30.mp4', seed=seed)
        rollouts = (args.treatment / 'rollouts' if seed == 601
                    else args.treatment / 'additional_rollouts' / f'seed{seed}')
        compose(f'KL-controlled PPO progress  |  {selection}', [
            ('100,352 steps', rollouts / 'step100352_deterministic'),
            ('501,760 steps', rollouts / 'step501760_deterministic'),
            ('1,003,520 steps', args.treatment / suffix)], 30,
            args.output / f'progress_seed{seed}_state30.mp4', seed=seed)


if __name__ == '__main__':
    main()
