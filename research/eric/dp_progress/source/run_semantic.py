from pathlib import Path
import os,sys,time,json,subprocess,traceback
b=Path(__file__).resolve().parent.parent;o=b/'output';o.mkdir(exist_ok=True)
r={'status':'running','started_at':time.time(),'scope':'mainmodelonly; existingDP backbone, trained shared demonstrationconditioned progress, actualSFTprefix anddirectactionRL; mainmodelonly','slurm_job_id':os.environ.get('SLURM_JOB_ID')}
(o/'execution.json').write_text(json.dumps(r))
try:
 code=subprocess.call([sys.executable,'-u',str(b/'source/train_semantic.py')]);r.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time())
except BaseException:r.update(status='failed',error=traceback.format_exc(),finished_at=time.time())
p=o/'terminal.tmp';p.write_text(json.dumps(r));p.replace(o/'terminal.json')
