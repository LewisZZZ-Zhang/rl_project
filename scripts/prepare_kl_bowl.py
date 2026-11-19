"""Freeze both bowl budgets and an independent engineering profile."""
import argparse
import json
from pathlib import Path
from rl_project.kl_bowl_train import derive_config
from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, budget, smoke in [('short', 'short', False), ('long', 'long', False), ('smoke', 'short', True)]:
        config = derive_config(ROOT / f'configs/native-5090/rebaseline/reward-place-bowl-visual-{budget}.json',
                               ROOT / f'outputs/native_5090_rebaseline/bowl_visual_shaped_{budget}/runs', smoke)
        (args.output / f'{name}.json').write_text(json.dumps(config, indent=2)+'\n')


if __name__ == '__main__':
    main()
