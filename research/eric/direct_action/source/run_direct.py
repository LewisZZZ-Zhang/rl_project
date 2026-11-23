import os,sys,json,time,subprocess,traceback
from pathlib import Path
b=Path(__file__).resolve().parent.parent;o=b/'output';o.mkdir(exist_ok=True)
r={'status':'running','started_at':time.time(),'scope':'direct continuous7Daction PPO after frozenSFTprefix; no candidate/refinement/denoiser training'}
(o/'execution.json').write_text(json.dumps(r))
try:
 data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
 free,gpu=max((int(x.split(',')[1]),int(x.split(',')[0])) for x in data.strip().splitlines())
 if free<3072:raise RuntimeError('Need3GiB free for renderer only; do not alter other jobs')
 env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(b/'source')+':'+str(b/'deps'),CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMBA_CACHE_DIR=str(b/'numba'),MPLCONFIGDIR=str(b/'matplotlib'),XDG_CACHE_HOME=str(b/'cache'))
 r.update(gpu=gpu,free_memory_MiB=free,model_device='CPU');(o/'execution.json').write_text(json.dumps(r))
 code=subprocess.call([sys.executable,str(b/'source/train_direct.py'),'--out',str(o)],env=env,cwd=b/'source')
 r.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=time.time())
except BaseException:r.update(status='failed',error=traceback.format_exc(),finished_at=time.time())
p=o/'terminal.tmp';p.write_text(json.dumps(r));p.replace(o/'terminal.json')
