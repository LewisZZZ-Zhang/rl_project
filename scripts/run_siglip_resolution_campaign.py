"""Complete the frozen visual experiment, paired comparison, diagnostics and demos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.siglip_resolution_train import validate_config
from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config_path = ROOT / 'configs/native-5090/siglip-resolution/formal.json'
    config = json.loads(config_path.read_text())
    validate_config(config)
    preflight = ROOT/'doc/results/siglip_resolution/libero_preflight'
    verification = json.loads((preflight/'verification.json').read_text())
    engineering = json.loads((preflight/'audit/summary.json').read_text())
    backup = json.loads((preflight/'backup_verified.json').read_text())
    validate_config(engineering['config'])
    if (not engineering['config']['engineering_smoke'] or not verification['passed']
            or not verification['deterministic_repeat_exact'] or not verification['sampled_repeat_exact']
            or not backup['verified_sha256'] or backup['raw_videos']!=9
            or [r['seed'] for r in verification['models']]!=[997,998,999]):
        parser.error('Require complete real-environment checks and verified backups')
    for row,checked in zip(engineering['seeds'],verification['models']):
        if (row['seed']!=checked['seed'] or row['actual_model_steps']!=2048
                or row['checkpoint_sha256']['final_model.zip']!=checked['model_sha256']
                or checked['raw_camera_shape']!=[3,224,224]
                or abs(checked['frozen_logprob_approx_kl_4_to_256'])>=1e-4
                or not checked['encoder_unchanged']):
            parser.error('Engineering model or native camera identity differs')
    if subprocess.check_output(['git', 'status', '--porcelain']).strip():
        parser.error('Commit all sources and the frozen profile before formal launch')
    status_path = args.output / 'campaign_status.json'
    directory = args.output / 'formal'
    if status_path.exists() or directory.exists():
        parser.error('Refuse to restart or overwrite an existing campaign')
    args.output.mkdir(parents=True, exist_ok=True)
    control = str((ROOT / config['control_runs']).parent)
    commands = [
        [sys.executable, 'scripts/run_kl_experiment.py', '--config', str(config_path), '--output', str(directory)],
        [sys.executable, 'scripts/compare_kl_experiment.py', '--control', control,
         '--treatment', str(directory), '--output', str(directory / 'comparison')],
        [sys.executable, 'scripts/diagnose_bowl_policy.py', '--stage', str(directory),
         '--output', str(directory / 'diagnosis_deterministic')],
        [sys.executable, 'scripts/diagnose_bowl_policy.py', '--stage', str(directory),
         '--output', str(directory / 'diagnosis_sampled'), '--sampled'],
        [sys.executable, 'scripts/build_kl_bowl_demo.py', '--budget', 'long', '--control', control,
         '--treatment', str(directory), '--resolution-comparison'],
    ]
    state = dict(coordinator_pid=os.getpid(), phase='running', started_at=time.time(), completed=[],
                 config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                 project_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                 engineering_verification_sha256=hashlib.sha256((preflight/'verification.json').read_bytes()).hexdigest(),
                 runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def record():
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2)+'\n')
        tmp.replace(status_path)
    record()
    try:
        for index, command in enumerate(commands):
            with (args.output / f'campaign_{index}.log').open('x') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                    env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                             MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl'))
                state.update(command_index=index, active_pid=child.pid, command=command)
                record()
                code = child.wait()
            if code:
                raise RuntimeError(f'Phase {index} failed with exit {code}; evidence retained')
            state['completed'].append(dict(command=command, exit_code=code))
        summary_path = directory / 'audit/summary.json'
        summary = json.loads(summary_path.read_text())
        if summary['config'] != config or [r['seed'] for r in summary['seeds']] != config['seeds']:
            raise ValueError('Summary differs from frozen formal group')
        state.update(phase='complete', active_pid=None, ended_at=time.time(),
                     observed_feasible=summary['observed_feasible'], stable_pass=summary['stable_pass'],
                     summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
        record()
    except BaseException as error:
        state.update(phase='error', error=str(error))
        record()
        raise


if __name__ == '__main__':
    main()
