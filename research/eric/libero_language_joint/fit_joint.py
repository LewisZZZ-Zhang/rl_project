"""Render aligned demonstrations, fit shared language actor and diffusion teacher."""
from joint_common import *
import h5py,copy,time
import xml.etree.ElementTree as ET
from libero.libero.utils.utils import postprocess_model_xml

def local_demo_xml(xml):
 xml=postprocess_model_xml(xml,{})
 root=ET.fromstring(xml)
 for elem in root.iter():
  old=elem.get('file')
  if old and '/assets/' in old and not Path(old).exists():
   elem.set('file',str(B/'upstream/LIBERO/libero/libero/assets'/old.split('/assets/',1)[1]))
 return ET.tostring(root,encoding='unicode')

torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
sft,policy=load_models();cache_path=O/'libero-features.pt'
if cache_path.exists():data=torch.load(cache_path,map_location='cpu',weights_only=False)
else:
 all_features=[];all_actions=[];all_targets=[];all_masks=[];all_tasks=[];all_splits=[];episodes=[];offset=0
 for task,name in enumerate(TASKS):
  env=make_env(task)
  with h5py.File(B/'datasets/libero_90'/(name+'_demo.hdf5'),'r') as file:
   for demo in range(50):
    ep=file[f'data/demo_{demo}'];actions=ep['actions'][:].astype(np.float32);states=ep['states'][:]
    env.reset();env.reset_from_xml_string(local_demo_xml(ep.attrs['model_file']));env.sim.reset()
    imgs=[];props=[];encoded=[]
    for j,st in enumerate(states):
     ob=env.set_init_state(st);props.append(state7(ob));imgs.append(pixels(ob))
     if len(imgs)==128 or j==len(states)-1:
      encoded.append(encode_images(policy,imgs));imgs=[]
    vis=torch.cat(encoded);prop=torch.tensor(np.stack(props),dtype=torch.float32)
    prev=torch.cat([vis[:1],vis[:-1]]);prev_prop=torch.cat([prop[:1],prop[:-1]])
    sm=policy.state_mean.cpu();ss=policy.state_std.cpu()
    f=torch.cat([prev,vis,((torch.stack([prev_prop,prop],1)-sm)/ss).reshape(len(prop),14),((prop[:1]-sm)/ss).expand(len(prop),-1),torch.arange(len(prop))[:,None]/400.],1)
    targets=[];masks=[]
    for j in range(len(actions)):
     ids=np.minimum(np.arange(j,j+16),len(actions)-1);targets.append(actions[ids]);masks.append((np.arange(j,j+16)<len(actions)).astype(np.float32))
    all_features.append(f);all_actions.append(torch.tensor(actions));all_targets.append(torch.tensor(np.stack(targets)));all_masks.append(torch.tensor(np.stack(masks)));all_tasks.append(torch.full((len(actions),),task));all_splits.append(torch.full((len(actions),),demo<45))
    episodes.append(dict(task=task,demo=demo,start=offset,stop=offset+len(actions)));offset+=len(actions)
    save('fit-stage.json',dict(stage='render_demonstration_features',task=task,demo=demo,frames=offset))
  env.close()
 data=dict(features=torch.cat(all_features),actions=torch.cat(all_actions),chunks=torch.cat(all_targets),masks=torch.cat(all_masks),tasks=torch.cat(all_tasks),train=torch.cat(all_splits),episodes=episodes,alignment='render saved states before their recorded actions; same state7/upright128 camera transform as rollout')
 torch.save(data,cache_path)
# Mix each LIBERO task and pushing equally in supervised optimization.
raw=data['features'].to(D);actions=data['actions'].to(D);task=data['tasks'].to(D);train=data['train'].to(D)
ids_by_task=[torch.where(train & (task==i))[0] for i in range(3)]
push=torch.load(B/'assets/bc-features.pt',map_location='cpu',weights_only=False)
pr=push['features'][:,:534].to(D);pa=push['actions'].to(D)
pg=[float(n.split('_d')[1].split('.h5')[0]) for n in push['episodes']]
ptext=[instruction(g,0) for g in pg];del push
params=[p for n,p in policy.named_parameters() if p.requires_grad and not n.startswith('critic.')]
opt=torch.optim.Adam(params,lr=3e-4)
if (O/'joint-bc.pt').exists():policy.load_state_dict(torch.load(O/'joint-bc.pt',map_location=D,weights_only=False)['policy'])
else:
 for update in range(10000):
  chosen=torch.cat([idx[torch.randint(len(idx),(64,),device=D)] for idx in ids_by_task]);pushids=torch.randint(len(pr),(64,),device=D)
  texts=[TEXTS[int(i)] for i in task[chosen].cpu().tolist()]+[ptext[int(i)//200] for i in pushids.cpu().tolist()]
  x=torch.cat([torch.cat([raw[chosen],pr[pushids]]),policy.encode_text(texts)],1)
  dist,_=policy.from_cache_signal(x);loss=(dist.mean.tanh()-torch.cat([actions[chosen],pa[pushids]])).square().sum(-1).mean()
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step()
  if (update+1)%250==0:save('fit-stage.json',dict(stage='joint_language_BC',update=update+1,loss=float(loss.detach())))
 torch.save(dict(policy=snapshot(policy),updates=10000),O/'joint-bc.pt')
del opt;policy.freeze_text()
with torch.no_grad():
 text=policy.cached_text(TEXTS);conditions=torch.cat([raw[:,:533],text[task]],1)
 bc_features=torch.cat([raw,text[task]],1)
 push_vec=policy.cached_text(ptext).repeat_interleave(200,0)
 torch.save(dict(features=bc_features.cpu(),actions=data['actions'],train=data['train'],tasks=data['tasks'],push_features=torch.cat([pr,push_vec],1).cpu(),push_actions=pa.cpu()),O/'joint-bc-features.pt')
valid=torch.where(~train)[0]
with torch.no_grad():
 errors=[]
 for ids in valid.split(256):
  dist,_=policy.from_cache_signal(bc_features[ids]);errors.append((dist.mean.tanh()-actions[ids]).square().sum(-1))
 save('bc-validation.json',dict(heldout_action_mse_sum7=float(torch.cat(errors).mean()),validation_frames=len(valid),scope='heldout demonstration action error, not rollout success'))
teacher=TextDiffusionTeacher(sft).to(D);teacher.train()
with torch.no_grad():teacher.action_mean.copy_(actions[train].mean(0));teacher.action_std.copy_(actions[train].std(0).clamp_min(.01))
ema=copy.deepcopy(teacher).eval();optimizer=torch.optim.AdamW(teacher.parameters(),lr=1e-4,weight_decay=1e-6)
chunks=data['chunks'].to(D);masks=data['masks'].to(D)
# Smaller diffusion microbatch controls activation memory; actor/PPO batches stay unchanged.
for update in range(10000):
 ids=torch.cat([idx[torch.randint(len(idx),(16,),device=D)] for idx in ids_by_task])
 loss=teacher.loss(conditions[ids],chunks[ids],masks[ids]);optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(teacher.parameters(),1.);optimizer.step()
 with torch.no_grad():
  for target,source in zip(ema.parameters(),teacher.parameters()):target.lerp_(source,.001)
  for target,source in zip(ema.buffers(),teacher.buffers()):target.copy_(source)
 if (update+1)%250==0:save('fit-stage.json',dict(stage='language_diffusion_teacher',update=update+1,loss=float(loss.detach())))
 if (update+1)%2000==0:
  tmp=O/'teacher.tmp';torch.save(dict(model=snapshot(teacher),ema=snapshot(ema),updates=update+1),tmp);tmp.replace(O/'teacher.pt')
save('fit-result.json',dict(status='completed',BC_updates=10000,teacher_updates=10000,shared_tasks=TEXTS,push_demonstrations_retained=True,policy_checkpoint='joint-bc.pt',teacher_checkpoint='teacher.pt',training_goal='shared task language, no numeric/taskid policy input',rollout_success='not yet evaluated'))
