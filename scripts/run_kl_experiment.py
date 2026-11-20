"""Train, audit and record all prespecified KL-intervention seeds and rollouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_rebaseline_5090 import commands
from rl_project.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config.get('experiment') not in ('bowl_auxiliary_bc_double_budget_v1', 'bowl_ppo_auxiliary_bc_v1', 'bowl_bc_reuse_low_learning_rate_v1', 'bowl_bc_initialized_ppo_v1', 'drawer_visual_shaped_target_kl_v1', 'drawer_visual_sparse_target_kl_v1', 'bowl_visual_shaped_target_kl_v1',
                                        'bowl_grasp_clearance_target_kl_v1', 'bowl_edge_grasp_pose_target_kl_v1', 'bowl_prefix_curriculum_target_kl_v1', 'bowl_frozen_siglip_target_kl_v1',
                                        'bowl_gsde_target_kl_v1', 'bowl_squashed_gsde_target_kl_v1', 'bowl_native224_siglip_target_kl_v1'):
        parser.error('Expected KL intervention profile')
    args.output.mkdir(parents=True, exist_ok=False)
    planned = commands(dict(kind='native', config=str(args.config)), args.output)
    planned.insert(1, [sys.executable, 'scripts/audit_kl_pair.py', '--config', str(args.config),
                      '--runs', str(args.output / 'runs'), '--output', str(args.output / 'paired_protocol.json')])
    status = dict(coordinator_pid=os.getpid(), phase='running', completed=[], started_at=time.time(),
                  config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def record():
        tmp = args.output / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2)+'\n')
        tmp.replace(args.output / 'status.json')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    try:
        for index, command in enumerate(planned):
            with (args.output / f'phase_{index}.log').open('x') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                status.update(command_index=index, command=command, active_pid=child.pid)
                record()
                code = child.wait()
            if code:
                raise RuntimeError(f'Phase {index} failed with exit {code}; outputs preserved')
            status['completed'].append(dict(command=command, exit_code=code))
        status.update(phase='complete', active_pid=None, ended_at=time.time())
        record()
    except BaseException as error:
        status.update(phase='error', error=str(error))
        record()
        raise


if __name__ == '__main__':
    main()
