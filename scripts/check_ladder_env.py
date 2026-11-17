"""Check official initial states and zero/random actions before a new task run."""
import argparse
import json
from pathlib import Path
import numpy as np
from rl_project.ladder_env import LadderEnv, TASKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'task': args.task, 'initial_states': [], 'baselines': []}
    for split in ('train', 'validation'):
        env = LadderEnv(args.task, split)
        try:
            for state_id in env.state_ids:
                obs, info = env.reset(seed=10000 + state_id, options={'initial_state_id': state_id})
                assert env.observation_space.contains(obs) and not info['is_success']
                result['initial_states'].append(info)
            if split == 'validation':
                for mode in ('zero', 'random'):
                    for state_id in env.state_ids:
                        env.reset(seed=10000 + state_id - 30, options={'initial_state_id': state_id})
                        rng = np.random.default_rng(20000 + state_id)
                        total = 0.0
                        for step in range(250):
                            action = np.zeros(7) if mode == 'zero' else rng.uniform(-1, 1, 7)
                            _, reward, done, truncated, info = env.step(action)
                            total += reward
                            if done or truncated:
                                break
                        result['baselines'].append(dict(mode=mode, steps=step + 1, total_return=total, **info))
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print({mode: sum(r['is_success'] for r in result['baselines'] if r['mode'] == mode)
           for mode in ('zero', 'random')})


if __name__ == '__main__':
    main()
