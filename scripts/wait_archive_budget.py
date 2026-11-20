"""Wait on the exact method17 campaign process, then archive once; never restart jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    base=ROOT/'outputs/aux_bc_budget';startup=read(base/'startup_verification.json')['controller']
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=base/'finalization')
    args=parser.parse_args()
    if not hasattr(os,'pidfd_open'):raise RuntimeError('Use system Python 3.9+ for process notification')
    archive_python=shlex.split(startup['cmdline'])[0]
    folder=args.output;folder.mkdir(parents=True,exist_ok=False)
    state=dict(phase='starting',pid=os.getpid(),started_at=time.time(),source_sha256=sha(Path(__file__)),
        watch_python=sys.executable,archive_python=archive_python,
        expected_controller=startup,archive_source_sha256=sha(ROOT/'scripts/archive_budget_results.py'))
    dependency_paths=list((ROOT/'src/rl_project').glob('*.py'))+[ROOT/'scripts'/name for name in (
        'archive_budget_results.py','archive_aux_bc_preflight.py','archive_bc_results.py','archive_bc_lr_results.py',
        'compare_budget_bc.py','compare_bc_lr.py','compare_bc_initialization.py','compare_bc_lr_drift.py','diagnose_bc_drift.py',
        'build_budget_formal_demo.py','build_bc_lr_demo.py','build_drawer_demo.py','run_budget_campaign.py',
        'run_budget_bc_controls.py','continue_budget_bc_control.py','summarize_ladder.py',
        'verify_budget_prefix.py','run_aux_bc_controls.py','continue_aux_bc_control.py','compare_aux_bc.py')]
    state['dependencies_sha256']={str(p.relative_to(ROOT)):sha(p) for p in dependency_paths}
    def record():
        temp=folder/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(folder/'status.json')
    record();descriptor=None
    try:
        # A pidfd cannot silently switch to a later process that reuses the PID.
        try:
            descriptor=os.pidfd_open(startup['pid'])
            proc=Path('/proc')/str(startup['pid'])
            ticks=int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])
            command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            if ticks!=startup['start_ticks'] or command!=startup['cmdline']:
                raise ValueError('Controller process identity differs; refuse to wait on an unrelated job')
            state.update(phase='waiting_on_exact_process',controller_identity_verified=True);record()
            select.select([descriptor],[],[])
        except (ProcessLookupError,FileNotFoundError):
            state['controller_already_ended']=True
        finally:
            if descriptor is not None:os.close(descriptor)
        campaign=read(base/'campaign_status.json')
        if (campaign['phase']!='complete' or campaign['active_pid'] is not None
                or len(campaign['completed'])!=12 or any(r['exit_code'] for r in campaign['completed'])):
            raise ValueError('Campaign ended without all twelve successful phases; no archive/restart')
        if sha(ROOT/'scripts/archive_budget_results.py')!=state['archive_source_sha256']:
            raise ValueError('Finalizer source changed while waiting')
        if any(sha(ROOT/name)!=digest for name,digest in state['dependencies_sha256'].items()):
            raise ValueError('Archive dependency changed while waiting')
        command=[archive_python,str(ROOT/'scripts/archive_budget_results.py')]
        state.update(phase='archiving',command=command,campaign_ended_at=campaign['ended_at']);record()
        with (folder/'archive.log').open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            state['active_pid']=child.pid;record();code=child.wait()
        state.update(exit_code=code,active_pid=None)
        if code:raise RuntimeError(f'Final archive failed with {code}; evidence retained')
        state.update(phase='complete',ended_at=time.time(),archive_sha256=sha(ROOT/'doc/results/aux_bc_budget/final/archive_sha256.json'))
        record();print(json.dumps(state),flush=True)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()
