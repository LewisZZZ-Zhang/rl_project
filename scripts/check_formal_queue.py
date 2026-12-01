"""Perform one scheduled check, auditing only newly completed formal runs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    """Export fresh process evidence, audit completion artifacts and list sync files."""
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',choices=['formal_v1','formal_extreme_v1','formal_midclip_v1','formal_lowmid_v1'],default='formal_v1');args=parser.parse_args()
    status_dir=ROOT/'outputs'/(args.campaign.removesuffix('_v1')+'_status')
    snapshot=json.loads(subprocess.check_output([sys.executable,'scripts/formal_status.py','--campaign',args.campaign],cwd=ROOT,text=True))
    files=[];new_results=[];active=[];issues=[]
    for row in snapshot['runs']:
        folder=ROOT/row['output']
        if row['status']=='complete':
            audit=folder/'artifact_audit.json'
            if not audit.exists():
                env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1')
                logpath=ROOT/'.runtime'/('audit_'+folder.name+'.log')
                with logpath.open('w') as log:
                    subprocess.run([sys.executable,'scripts/audit_formal_run.py',str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                result=json.loads(audit.read_text());final=result['evaluations'][-1]
                new_results.append(dict(id=row['id'],successes=final['successes'],train=final['groups']['train']['successes'],heldout=final['groups']['heldout']['successes']))
            assert json.loads(audit.read_text())['passed']
            for name in ['manifest.json','complete.json','artifact_audit.json','episodes.jsonl','optimizer_updates.jsonl','progress.csv']:
                files.append(str((folder/name).relative_to(ROOT)))
            files.extend(str(p.relative_to(ROOT)) for p in folder.glob('step*/evaluation/summary.json'))
        elif row['status'] not in ['queued','external']:
            record={k:row[k] for k in ['id','gpu','status','alive','stage','steps','target']}
            evidence=folder/'progress.json'
            if row['stage']=='evaluation':
                candidates=list(folder.glob('step*/evaluation/summary.json'))
                if candidates:evidence=max(candidates,key=lambda p:p.stat().st_mtime)
            record['evidence_age_seconds']=round(time.time()-evidence.stat().st_mtime) if evidence.exists() else None
            if record['evidence_age_seconds'] is not None and record['evidence_age_seconds']>1200:issues.append(row['id']+': stale progress; inspect, do not assume termination')
            if (folder/'failure.json').exists():issues.append(row['id']+': failure.json exists')
            active.append(record)
    target=status_dir/'files_to_sync.txt';target.write_text('\n'.join(files)+'\n')
    report=dict(snapshot_time=snapshot['updated'],scheduler_alive=snapshot['scheduler_alive'],queue_status=snapshot['status'],externally_assigned=[r['id'] for r in snapshot['runs'] if r['status']=='external'],completed=sum(r['status']=='complete' for r in snapshot['runs']),new_audited_results=new_results,active=active,issues=issues,free_disk_gib=round(shutil.disk_usage(ROOT).free/1024**3,1))
    (status_dir/'check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
