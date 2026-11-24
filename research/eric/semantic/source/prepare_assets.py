"""Prepare published semantic IC-VFE assets on cloud, never on the controller PC."""
from pathlib import Path
import subprocess,json,hashlib,os,time
ROOT=Path(__file__).resolve().parent.parent;A=ROOT/'assets';A.mkdir(exist_ok=True)
ENV=os.environ.copy();ENV['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
def fetch(url,dest):
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists() and (dest.name!='checkpoint_step_10000.pt' or dest.stat().st_size==2853578843):return
 subprocess.run(['curl','-4','-L','--fail','--retry','2','--connect-timeout','10','--max-time','7200','-C','-',url,'-o',str(dest)],check=True,env=ENV)
def snapshot_small(repo,dest):
 meta=dest/'repo-metadata.json';fetch('https://huggingface.co/api/models/'+repo,meta);d=json.loads(meta.read_text());rev=d['sha']
 for r in d['siblings']:
  n=r['rfilename']
  if '/' not in n and (n.endswith('.json') or n.endswith('.model') or n.endswith('.jinja')):
   fetch('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+n,dest/n)
 return {'repo':repo,'revision':rev,'weights_downloaded':False}
base='https://huggingface.co/Lewis31231/vfe-gemma270m-dualres-context177/resolve/b144958f717881a3e96eeb813dc1da6dc4319e7c/'
d=A/'ic_vfe';d.mkdir(exist_ok=True)
for n in ['run_config.json','paper-release/model_config.json','paper-release/tensor_schema.json']:fetch(base+n,d/n)
p=d/'checkpoint_step_10000.pt';fetch(base+p.name,p)
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
assert p.stat().st_size==2853578843 and h.hexdigest()=='48e8b9b4c11882d8d5d1e0bece4fff4d0b05ca82810c225b5182a02d90794432'
# Public metadata/tokenizer mirrors only. All learned model tensors come from
# the pinned original IC-VFE checkpoint, loaded strictly without missing keys.
mirrors=[snapshot_small('unsloth/gemma-3-270m',A/'gemma270-config'),snapshot_small('unsloth/gemma-3-4b-pt',A/'gemma4b-config')]
(A/'provenance.json').write_text(json.dumps({'checkpoint_repo':'Lewis31231/vfe-gemma270m-dualres-context177','revision':'b144958f717881a3e96eeb813dc1da6dc4319e7c','sha256':h.hexdigest(),'mirrors_metadata_only':mirrors},indent=2))
(A/'READY').write_text(str(time.time()))
