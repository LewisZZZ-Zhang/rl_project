"""Finite GPU experiment wrapper with atomic terminal event; no model polling."""
raise SystemExit('Retired task-specific distance progress prototype. Use the general IC-VFE semantic progress direction documented in GENERAL_PROGRESS_PROTOCOL.json.')
from pathlib import Path
import os,sys,json,time,subprocess,traceback
b=Path(__file__).resolve().parent.parent;o=b/'output';o.mkdir(exist_ok=True)
r={'status':'running','started_at':time.time(),'scope':'matched none/oracle/learned visual progress inputs to direct-actionRL after actual frozenSFTprefix; sourceprojects read-only'}
def save(name):
 p=o/(name+'.tmp');p.write_text(json.dumps(r));p.replace(o/name)
save('execution.json')
try:
 data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
 free,gpu=max((int(x.split(',')[1]),int(x.split(',')[0])) for x in data.strip().splitlines() if int(x.split(',')[0])!=1)
 if free<16384:raise RuntimeError('Need16GiB free; do not change other jobs')
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(b/'source')+':'+str(b/'deps'),CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMBA_CACHE_DIR=str(b/'numba'),MPLCONFIGDIR=str(b/'matplotlib'),XDG_CACHE_HOME=str(b/'cache'))
 r.update(gpu=gpu,free_memory_MiB=free,model_device='CUDA:0',sft_device='CUDA:0');save('execution.json')
 code=subprocess.call([sys.executable,'-u',str(b/'source/progress_trial.py')],cwd=b/'source',env=env)
 r.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time())
except BaseException:r.update(status='failed',error=traceback.format_exc(),finished_at=time.time())
save('terminal.json')
