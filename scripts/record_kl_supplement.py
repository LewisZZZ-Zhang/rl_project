"""Record the disclosed supplementary coverage of both remaining drawer seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    args = parser.parse_args()
    if json.loads((args.treatment / 'status.json').read_text())['phase'] != 'complete':
        parser.error('Complete the original experiment before supplementary recording')
    output = args.treatment / 'supplement'
    output.mkdir(parents=True, exist_ok=False)
    tasks = []
    for seed in (602, 603):
        for group, directory in [('control', args.control), ('treatment', args.treatment)]:
            tasks.append((f'{group}_seed{seed}_final', [sys.executable, 'scripts/replay_ladder.py',
                '--run', str(directory / 'runs' / f'seed{seed}'), '--output',
                str(directory / 'additional_replay' / f'seed{seed}'), '--video', '--additional-seed']))
        for step in (100352, 501760):
            for sampled in (False, True):
                mode = 'sampled' if sampled else 'deterministic'
                command = [sys.executable, 'scripts/replay_ladder.py', '--run',
                    str(args.treatment / 'runs' / f'seed{seed}' / 'checkpoints' / f'step{step}'),
                    '--output', str(args.treatment / 'additional_rollouts' / f'seed{seed}' / f'step{step}_{mode}'),
                    '--intermediate-step', str(step), '--video', '--additional-seed']
                if sampled:
                    command += ['--action-seed', '20261119']
                tasks.append((f'treatment_seed{seed}_step{step}_{mode}', command))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    def run(task):
        name, command = task
        with (output / f'{name}.log').open('x') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        return dict(name=name, command=command, exit_code=result.returncode)
    status = dict(selection='All remaining seeds, decided after interim results; fixed states 30–32',
                  coordinator_pid=os.getpid(), phase='running', completed=[])
    def record():
        tmp = output / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2)+'\n')
        tmp.replace(output / 'status.json')
    record()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run, task) for task in tasks]):
            status['completed'].append(future.result())
            record()
    status['phase'] = 'error' if any(r['exit_code'] for r in status['completed']) else 'complete'
    record()
    if status['phase'] != 'complete':
        raise RuntimeError('Supplementary replay failed; all outputs retained')


if __name__ == '__main__':
    main()
