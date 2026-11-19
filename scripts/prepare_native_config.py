"""Create a new native-machine profile while retaining the historical source."""
import argparse
import json
from pathlib import Path

from rl_project.native_train import derive_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = derive_config(args.reference, args.smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
