"""Freeze the gSDE candidate and independent real-environment engineering seeds."""
import argparse
import json
from pathlib import Path
from rl_project.squashed_gsde_train import derive_config
from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for name,smoke in [('formal',False),('smoke',True)]:
        config = derive_config(ROOT/'configs/native-5090/gsde/formal.json',
                               ROOT/'outputs/gsde/formal/runs',smoke)
        (args.output/f'{name}.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__ == '__main__':
    main()
