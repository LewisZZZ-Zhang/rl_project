"""Advance the KL-controlled method through the prespecified bowl budgets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / 'campaign_status.json'
    if status_path.exists() or any((args.output / budget).exists() for budget in ('short', 'long')):
        parser.error('Refuse to overwrite or restart existing campaign')
    drawer = json.loads((ROOT / 'doc/results/kl_drawer/final/audit/summary.json').read_text())
    if not drawer['stable_pass']:
        parser.error('Expected the completed, stable drawer progression result')
    state = dict(coordinator_pid=os.getpid(), phase='running', started_at=time.time(), completed=[],
                 gate='After complete short budget: any scheduled validation >=80% permits task progression; otherwise run long from scratch',
                 runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def record():
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2)+'\n')
        tmp.replace(status_path)
    record()
    try:
        for budget in ('short', 'long'):
            config = f'configs/native-5090/kl-bowl/{budget}.json'
            directory = args.output / budget
            commands = [
                [sys.executable, 'scripts/run_kl_experiment.py', '--config', config, '--output', str(directory)],
                [sys.executable, 'scripts/compare_kl_experiment.py', '--control',
                 f'outputs/native_5090_rebaseline/bowl_visual_shaped_{budget}', '--treatment', str(directory),
                 '--output', str(directory / 'comparison')],
            ]
            for index, command in enumerate(commands):
                with (args.output / f'{budget}_{index}.log').open('x') as log:
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                        env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
                    state.update(budget=budget, active_pid=child.pid, command=command)
                    record()
                    code = child.wait()
                if code:
                    raise RuntimeError(f'{budget} phase {index} failed with exit {code}; evidence retained')
            summary_path = directory / 'audit/summary.json'
            summary = json.loads(summary_path.read_text())
            if (summary['config'] != json.loads((ROOT / config).read_text())
                    or [r['seed'] for r in summary['seeds']] != [701, 702, 703]):
                raise ValueError('Gate evidence differs from the frozen complete group')
            state['completed'].append(dict(budget=budget, observed_feasible=summary['observed_feasible'],
                stable_pass=summary['stable_pass'], summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest()))
            if summary['observed_feasible']:
                state['decision'] = 'Feasible checkpoint observed; current fixed budget completed before stopping the budget ladder'
                break
        state.update(phase='complete', active_pid=None, ended_at=time.time())
        record()
    except BaseException as error:
        state.update(phase='error', error=str(error))
        record()
        raise


if __name__ == '__main__':
    main()
