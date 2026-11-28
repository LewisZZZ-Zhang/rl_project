from pathlib import Path
import os,json,time,subprocess,sys
B=Path(__file__).resolve().parent.parent;O=B/'output';O.mkdir(exist_ok=True)
r={'status':'running','stage':'prepare_LIBERO_assets_runtime','started_at':time.time()}
def save(n,d):
 p=O/(n+'.tmp');p.write_text(json.dumps(d,indent=2));p.replace(O/n)
save('prepare-stage.json',r)
try:
 upstream=B/'upstream/LIBERO'
 if not (upstream/'.git').exists():
  subprocess.run(['git','clone','--depth','1','https://github.com/Lifelong-Robot-Learning/LIBERO.git',str(upstream)],check=True)
 subprocess.run([sys.executable,'-m','pip','install','--upgrade','pip==25.3','setuptools==80.9.0','wheel==0.45.1'],check=True)
 subprocess.run([sys.executable,'-m','pip','install','opencv-python==4.11.0.86','pynput==1.7.7','evdev==1.7.1','robosuite==1.4.1','mujoco==2.3.7','bddl==1.0.1','numpy==1.26.4','easydict','gym','h5py','imageio','imageio-ffmpeg','diffusers==0.33.1','huggingface_hub','einops','numba==0.60.0','matplotlib'],check=True)
 from huggingface_hub import hf_hub_download
 tasks=['KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet','KITCHEN_SCENE6_close_the_microwave','KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet']
 for task in tasks:
  r.update(stage='download_demonstrations',task=task);save('prepare-stage.json',r)
  hf_hub_download(repo_id='yifengzhu-hf/LIBERO-datasets',repo_type='dataset',filename='libero_90/'+task+'_demo.hdf5',local_dir=str(B/'datasets'),token=False)
 config=B/'libero-config';config.mkdir(exist_ok=True)
 root=upstream/'libero/libero'
 import yaml
 (config/'config.yaml').write_text(yaml.safe_dump({'benchmark_root':str(root),'bddl_files':str(root/'bddl_files'),'init_states':str(root/'init_files'),'datasets':str(B/'datasets'),'assets':str(root/'assets')}))
 sys.path.insert(0,str(upstream));os.environ['LIBERO_CONFIG_PATH']=str(config)
 import h5py,torch,robosuite,mujoco
 files=[]
 for task in tasks:
  path=B/'datasets/libero_90'/(task+'_demo.hdf5')
  with h5py.File(path,'r') as f:
   demo=f['data/demo_0'];files.append({'task':task,'episodes':len(f['data']),'first_episode_arrays':list(demo.keys()),'observation_arrays':list(demo['obs'].keys()),'actions_shape':list(demo['actions'].shape),'image_shape':list(demo['obs/agentview_rgb'].shape)})
 from libero.libero.envs import OffScreenRenderEnv
 save('assets.json',{'files':files,'robosuite':robosuite.__version__,'mujoco':mujoco.__version__,'torch':torch.__version__,'upstream_commit':subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()})
 r.update(status='completed',stage='assets_ready',finished_at=time.time())
except BaseException:
 import traceback
 r.update(status='failed',error=traceback.format_exc(),finished_at=time.time());save('prepare-terminal-v4.json',r);raise
save('prepare-terminal-v4.json',r)
