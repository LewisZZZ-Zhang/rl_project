"""Capture the initial scene without changing the training observation."""

import argparse
from pathlib import Path

import imageio.v3 as iio

from rl_project.env import DrawerEnv


def main():
    """Save a rendered scene to inspect robot and drawer placement."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="outputs/task_initial.png")
    args = parser.parse_args()
    env = DrawerEnv(render_mode="rgb_array")
    try:
        _, info = env.reset(seed=0)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(target, env.render())
        print({"image": str(target), **info})
    finally:
        env.close()


if __name__ == "__main__":
    main()
