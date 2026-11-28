from pathlib import Path
import os,ctypes,select,signal,time,json,subprocess
b=Path('/home/yl11949/server-data/physical-rl/libero-minilm-scratch-v1');o=b/'output'
lib=ctypes.CDLL(None,use_errno=True);fd=lib.inotify_init1(os.O_NONBLOCK);wd=lib.inotify_add_watch(fd,os.fsencode(o),0x80|0x100|0x8)
if fd<0 or wd<0:raise OSError(ctypes.get_errno(),'inotify setup')
import torch
while True:
 cp=o/'joint-bc.pt'
 if cp.exists():
  checkpoint=torch.load(cp,map_location='cpu',weights_only=False)
  complete=checkpoint.get('updates')==10000
  del checkpoint
  if complete:break
 select.select([fd],[],[])
 try:os.read(fd,65536)
 except BlockingIOError:pass
os.close(fd)
parent=int((o/'scratch-fit-pid').read_text());children=Path(f'/proc/{parent}/task/{parent}/children')
for pid in ([int(x) for x in children.read_text().split()] if children.exists() else []):
 if 'fit_scratch.py' in Path(f'/proc/{pid}/cmdline').read_text():os.kill(pid,signal.SIGTERM)
# Let the wrapper write its interrupted terminal before starting a new wrapper.
for _ in range(100):
 if (o/'fit-terminal.json').exists():break
 time.sleep(.1)
if Path(f'/proc/{parent}').exists():
 try:os.kill(parent,signal.SIGTERM)
 except ProcessLookupError:pass
if (o/'fit-terminal.json').exists():(o/'fit-terminal.json').replace(o/'fit-terminal-teacher-removal-transition.json')
e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES='6',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',LIBERO_CONFIG_PATH=str(b/'libero-config'),PYTHONPATH=str(b/'source')+':'+str(b/'upstream/LIBERO'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
with (o/'scratch-fit-actor-only.log').open('a') as log:
 p=subprocess.Popen([str(b/'runtime-reuse/bin/python'),'-u',str(b/'source/run_scratch_fit.py')],cwd=b,env=e,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
(o/'scratch-fit-pid').write_text(str(p.pid));(o/'actor-only-switch.json').write_text(json.dumps(dict(status='completed',pid=p.pid,BC_updates_preserved=10000,teacher_removed=True,finished_at=time.time())))
