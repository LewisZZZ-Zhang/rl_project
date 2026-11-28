"""Scratch visual BC and teacher from aligned raw LIBERO demonstrations."""
from joint_common import *
import h5py,copy,time,xml.etree.ElementTree as ET
from libero.libero.utils.utils import postprocess_model_xml

torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
def local_xml(xml):
 root=ET.fromstring(postprocess_model_xml(xml,{}))
 for e in root.iter():
  p=e.get('file')
  if p and '/assets/' in p and not Path(p).exists():e.set('file',str(B/'upstream/LIBERO/libero/libero/assets'/p.split('/assets/',1)[1]))
 return ET.tostring(root,encoding='unicode')
raw_path=O/'aligned-raw.h5'
if not raw_path.exists():
 tmp=O/'aligned-raw.partial.h5'
 with h5py.File(tmp,'w') as out:
  for task,name in enumerate(TASKS):
   env=make_env(task)
   with h5py.File(B/'datasets/libero_90'/(name+'_demo.hdf5'),'r') as src:
    for demo in range(50):
     ep=src[f'data/demo_{demo}'];env.reset();env.reset_from_xml_string(local_xml(ep.attrs['model_file']));env.sim.reset()
     n=len(ep['actions']);g=out.create_group(f'{task}-{demo}');rgb=g.create_dataset('rgb',(n,2,3,128,128),dtype='u1');state=[]
     for j,st in enumerate(ep['states']):
      ob=env.set_init_state(st);rgb[j]=pixels(ob);state.append(state7(ob))
     g.create_dataset('state',data=np.asarray(state));g.create_dataset('actions',data=ep['actions'][:]);g.attrs['task']=task;g.attrs['train']=demo<45
     save('fit-stage.json',dict(stage='render_before_action_demonstrations',task=task,demo=demo,frames=n))
   env.close()
 tmp.replace(raw_path)
rgbs=[];states=[];actions=[];previous=[];initial=[];clocks=[];tasks=[];splits=[];chunk_ids=[];masks=[];offset=0
with h5py.File(raw_path,'r') as f:
 for task in range(3):
  for demo in range(50):
   g=f[f'{task}-{demo}'];n=len(g['actions']);ids=np.arange(n)
   rgbs.append(g['rgb'][:]);states.append(g['state'][:]);actions.append(g['actions'][:]);previous.extend(offset+np.maximum(ids-1,0));initial.extend([offset]*n);clocks.extend(ids/400.);tasks.extend([task]*n);splits.extend([demo<45]*n)
   chunk_ids.extend(offset+np.minimum(ids[:,None]+np.arange(16)[None,:],n-1));masks.extend((ids[:,None]+np.arange(16)[None,:]<n).astype('f'));offset+=n
rgb=np.concatenate(rgbs);del rgbs
state=np.concatenate(states).astype('f');act=np.concatenate(actions).astype('f');del states,actions
previous=np.asarray(previous);initial=np.asarray(initial);clocks=np.asarray(clocks,dtype='f');tasks=np.asarray(tasks);train=np.asarray(splits);chunk_ids=np.asarray(chunk_ids);masks=torch.tensor(np.asarray(masks),device=D)
sft,policy=load_models()
with torch.no_grad():
 sm=torch.tensor(state[train].mean(0),device=D);ss=torch.tensor(state[train].std(0).clip(.01),device=D)
 for model in [sft,policy]:model.state_mean.copy_(sm);model.state_std.copy_(ss)
pools=[np.flatnonzero(train & (tasks==k)) for k in range(3)];rng=np.random.default_rng(42)
def input_batch(ids):
 return (torch.as_tensor(np.stack([rgb[previous[ids]],rgb[ids]],axis=1),device=D),torch.tensor(np.stack([state[previous[ids]],state[ids]],axis=1),device=D),torch.tensor(state[initial[ids]],device=D),[TEXTS[k] for k in tasks[ids]],torch.tensor(clocks[ids],device=D))
def cache_batch(ids):return policy.cache_features(*input_batch(ids))
params=[p for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('critic.')]
optimizer=torch.optim.Adam(params,lr=3e-4)
for update in range(10000):
 start=time.monotonic();ids=np.array([rng.choice(pools[(i+update)%3]) for i in range(256)]);optimizer.zero_grad();total=0.
 # Eight microbatches retain global batch256 while training the visual backbone.
 for sub in np.array_split(ids,8):
  dist,_=policy.from_cache_signal(cache_batch(sub));target=torch.tensor(act[sub],device=D)
  loss=(dist.mean.tanh()-target).square().sum(-1).mean();(loss/8).backward();total+=float(loss.detach())/8
 nn.utils.clip_grad_norm_(params,1.);optimizer.step()
 if (update+1)%50==0:save('fit-stage.json',dict(stage='scratch_visual_language_BC',update=update+1,loss=total,seconds_per_update=time.monotonic()-start,global_batch=256,microbatch=32))
 if (update+1)%1000==0:
  tmp=O/'joint-bc.tmp';torch.save(dict(policy=snapshot(policy),updates=update+1,initialization='random robotics; frozen pretrained MiniLM'),tmp);tmp.replace(O/'joint-bc.pt')
# Complete visual training before constructing any reusable features.
for p in policy.encoder.parameters():p.requires_grad_(False)
policy.encoder.eval();policy.freeze_text()
with torch.no_grad():
 feats=torch.cat([cache_batch(ids).cpu() for ids in np.array_split(np.arange(len(act)),max(1,(len(act)+63)//64))])
 valid=np.flatnonzero(~train);errors=[]
 for ids in np.array_split(valid,max(1,(len(valid)+255)//256)):
  dist,_=policy.from_cache_signal(feats[ids].to(D));errors.append((dist.mean.tanh()-torch.tensor(act[ids],device=D)).square().sum(-1))
 save('bc-validation.json',dict(heldout_action_mse_sum7=float(torch.cat(errors).mean()),frames=len(valid),scope='heldout demonstrations; rollout evaluation follows'))
torch.save(dict(features=feats,actions=torch.tensor(act),train=torch.tensor(train),tasks=torch.tensor(tasks)),O/'joint-bc-features.pt')
del optimizer,params,rgb
teacher=TextDiffusionTeacher(sft).to(D)
with torch.no_grad():teacher.action_mean.copy_(torch.tensor(act[train].mean(0),device=D));teacher.action_std.copy_(torch.tensor(act[train].std(0).clip(.01),device=D))
ema=copy.deepcopy(teacher).eval();optimizer=torch.optim.AdamW(teacher.parameters(),lr=1e-4,weight_decay=1e-6)
feats=feats.to(D);condition=torch.cat([feats[:,:533],feats[:,534:]],1);chunks=torch.tensor(act[chunk_ids],device=D)
for update in range(10000):
 ids=np.concatenate([rng.choice(p,16) for p in pools]);loss=teacher.loss(condition[ids],chunks[ids],masks[ids]);optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(teacher.parameters(),1.);optimizer.step()
 with torch.no_grad():
  for t,s in zip(ema.parameters(),teacher.parameters()):t.lerp_(s,.001)
  for t,s in zip(ema.buffers(),teacher.buffers()):t.copy_(s)
 if (update+1)%250==0:save('fit-stage.json',dict(stage='scratch_diffusion_teacher',update=update+1,loss=float(loss.detach())))
 if (update+1)%2000==0:
  tmp=O/'teacher.tmp';torch.save(dict(model=snapshot(teacher),ema=snapshot(ema),updates=update+1),tmp);tmp.replace(O/'teacher.pt')
save('fit-result.json',dict(status='completed',BC_updates=10000,teacher_updates=10000,tasks=TEXTS,robotics_initialization='random',text_encoder='frozen pretrained MiniLM',visual_training='raw before-action RGB',old_checkpoint_reuse=False,old_feature_reuse=False,push_replay=False,scope='three LIBERO tasks; fresh start, no prior pushing capability retained'))
