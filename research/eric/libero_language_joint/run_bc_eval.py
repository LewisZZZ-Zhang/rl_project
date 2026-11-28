from pathlib import Path
import json,time,subprocess,sys,traceback,os
b=Path(__file__).resolve().parent.parent;o=b/'bc-actor-eval';o.mkdir(exist_ok=True)
r=dict(status='running',stage='frozen_BC_actor_evaluation',started_at=time.time(),job=os.environ.get('SLURM_JOB_ID'))
try:
 code=subprocess.call([sys.executable,'-u',str(b/'source/evaluate_bc_actor.py')]);r.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time())
except BaseException:r.update(status='failed',error=traceback.format_exc(),finished_at=time.time())
p=o/'terminal.tmp';p.write_text(json.dumps(r));p.replace(o/'terminal.json')
sys.exit(r.get('exit_code',1))
