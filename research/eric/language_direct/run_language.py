from pathlib import Path
import os,sys,time,json,subprocess,traceback
b=Path(__file__).resolve().parent.parent;o=b/'output';o.mkdir(exist_ok=True)
config=json.loads((b/'run-config.json').read_text()) if (b/'run-config.json').exists() else {}
r={'status':'running','started_at':time.time(),'scope':'language-conditioned BC then full-action PPO; text-only goal; resume prefix8 policy; fullRL only; no success gates' if config.get('progress_enabled',True) is False else 'mainmodel; existingDP backbone, shared progress anddirectactionRL','slurm_job_id':os.environ.get('SLURM_JOB_ID')}
(o/'execution.json').write_text(json.dumps(r))
try:
 code=subprocess.call([sys.executable,'-u',str(b/'source/train_language.py')]);r.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time())
except BaseException:r.update(status='failed',error=traceback.format_exc(),finished_at=time.time())
p=o/'terminal.tmp';p.write_text(json.dumps(r));p.replace(o/'terminal.json')
