"""Freeze formal and separate engineering profiles against completed controls."""
import argparse
import json
from pathlib import Path
from rl_project.kl_train import derive_config
from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for smoke, name in ((False, 'formal'), (True, 'smoke')):
        config = derive_config(ROOT / 'configs/native-5090/rebaseline/reward-open-drawer-visual-long.json',
                               ROOT / 'outputs/native_5090_rebaseline/drawer_open_visual_shaped/runs', smoke)
        (args.output / f'{name}.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    main()
