"""Validate and atomically publish completed curriculum evidence on the 5090."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from write_curriculum_report import load_final_evidence,FORMAL_COMMIT

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'doc/results/curriculum/final')
    args=parser.parse_args()
    base=ROOT/'outputs/curriculum';stage=base/'formal'
    campaign=json.loads((base/'campaign_status.json').read_text())
    if (campaign['phase']!='complete' or campaign['active_pid'] is not None
            or campaign['project_commit']!=FORMAL_COMMIT or len(campaign['completed'])!=5
            or any(r['exit_code'] for r in campaign['completed'])):
        parser.error('Require the existing formal campaign to finish; never restart it here')
    if args.output.exists():raise FileExistsError(args.output)
    control=ROOT/'outputs/grasp_pose/formal'
    work=base/f'finalization_{time.time_ns()}'
    work.mkdir(parents=True,exist_ok=False)
    status=dict(phase='running',started_at=time.time(),coordinator_pid=os.getpid(),completed=[],
                output=str(args.output),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def record():
        temporary=work/'status.tmp';temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(work/'status.json')
    def run(command,label):
        with (work/f'{label}.log').open('x') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        status['completed'].append(label);record()
    record()
    try:
        run([sys.executable,'scripts/summarize_bowl_behavior.py','--control',str(control),'--treatment',str(stage),
             '--output',str(base/'behavior_summary.json')],'behavior')
        run([sys.executable,'scripts/summarize_bowl_actions.py','--control',str(control),'--treatment',str(stage),
             '--output',str(base/'action_continuity.json')],'actions')
        files=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(stage.rglob('*')) if p.is_file()]
        manifest=work/'manifest.json';manifest.write_text(json.dumps(files,indent=2)+'\n')
        staging=args.output.with_name(f'.{args.output.name}-staging-{time.time_ns()}')
        status['staging']=str(staging);record()
        run([sys.executable,'scripts/archive_kl_bowl.py','--stage',str(stage),'--backup-manifest',str(manifest),
             '--output',str(staging),'--storage-scope','single_host'],'integrity_archive')
        for name in ('campaign_status.json','behavior_summary.json','action_continuity.json'):
            shutil.copy2(base/name,staging/name)
        evidence=load_final_evidence(staging)
        if evidence is None:raise ValueError('Missing complete curriculum evidence')
        (staging/'curriculum_distribution.json').write_text(json.dumps(evidence['distribution'],indent=2)+'\n')
        status['completed'].append('strict_report_evidence_validation');record()
        # Same filesystem: expose the complete directory only after every check passes.
        if args.output.exists():raise FileExistsError(args.output)
        staging.rename(args.output)
        status.update(phase='complete',ended_at=time.time());record()
        print(json.dumps(dict(output=str(args.output),seed_count=len(evidence['summary']['seeds']),
            mean_original_state_success_rate=evidence['summary']['mean_success_rate'],
            storage_scope=evidence['backup']['storage_scope'],finalization_record=str(work/'status.json'))))
    except BaseException as error:
        status.update(phase='error',error=str(error));record();raise


if __name__=='__main__':main()
