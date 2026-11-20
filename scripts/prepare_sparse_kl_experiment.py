"""Prepare the missing sparse-reward plus KL drawer arm; does not launch jobs."""
import argparse
import json
from pathlib import Path
from rl_project.sparse_kl_train import derive_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profiles = {name: derive_config(smoke) for name, smoke in [('formal', False), ('smoke', True)]}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, config in profiles.items():
        (args.output / f'{name}.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    main()
