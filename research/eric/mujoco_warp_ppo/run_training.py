import os,sys,json,time,subprocess,traceback
from pathlib import Path
B=Path(os.environ['WARP_WORKSPACE']);r=dict(started_at=time.time(),status='running')
try:
 for name in ['export_resets.py','train_warp.py','evaluate_native.py']:
  r['stage']=name
  (B/'output/training-stage.json').write_text(json.dumps(r))
  subprocess.run([sys.executable,'-u',str(B/'source'/name)],check=True)
 r.update(status='completed',exit_code=0)
except BaseException:r.update(status='failed',exit_code=1,error=traceback.format_exc());traceback.print_exc()
r['finished_at']=time.time();p=B/'output/training-terminal.tmp';p.write_text(json.dumps(r,indent=2));p.replace(B/'output/training-terminal.json')
