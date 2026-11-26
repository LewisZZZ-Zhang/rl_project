"""Read-only diagnostic for train/evaluation policy and cached-feature consistency."""
import sys,json,pickle
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
sys.path.insert(0,str(Path.cwd()/'scripts'))
from run_report_ppo import make_encoder
from rl_project.report_native_env import ReportNativeEnv

torch.set_num_threads(2)
encoder=make_encoder('cuda')
records=[]
for task in ['T1','T2']:
 run=Path(f'outputs/report_development_{task.lower()}_shhpc_seed1199_v1')
 with (run/'final_normalization.pkl').open('rb') as f:norm=pickle.load(f)
 model=PPO.load(run/'final_model.zip',device='cuda')
 env=ReportNativeEnv(task,'official50',400)
 try:
  for sid in [0,30]:
   obs,_=env.reset(seed=7000+sid,options={'initial_state_id':sid})
   raw={k:v[None] for k,v in obs.items()}
   a=encoder.encode_observations(norm.normalize_obs(raw),[env.instruction])
   b=encoder.encode_observations(norm.normalize_obs(raw),[env.instruction])
   assert all(np.array_equal(a[k],b[k]) for k in a)
   tensor={k:torch.as_tensor(v,device='cuda') for k,v in a.items()}
   def forward(training,grad):
    model.policy.set_training_mode(training)
    with torch.set_grad_enabled(grad):
     values,logp,entropy=model.policy.evaluate_actions(tensor,torch.zeros((1,7),device='cuda'))
     dist=model.policy.get_distribution(tensor).distribution
     return [x.detach().clone() for x in (values,logp,entropy,dist.loc,dist.scale)]
   reference=forward(False,False)
   for name,training,grad in [('train_no_grad',True,False),('train_checkpoint_grad',True,True)]:
    candidate=forward(training,grad)
    differences=[float((x-y).abs().max()) for x,y in zip(reference,candidate)]
    refdist=torch.distributions.Normal(reference[3].double(),reference[4].double())
    newdist=torch.distributions.Normal(candidate[3].double(),candidate[4].double())
    kl=float(torch.distributions.kl_divergence(refdist,newdist).sum(-1).abs().max())
    records.append(dict(task=task,initial_state_id=sid,mode=name,value_logp_entropy_mean_std_max_abs_diff=differences,same_weights_gaussian_kl=kl))
    assert all(np.isfinite(differences)) and np.isfinite(kl)
 finally:env.close()
 del model
out=Path('outputs/report_policy_mode_diagnostic_v3.json')
out.write_text(json.dumps(dict(finite_outputs=True,records=records,deterministic_frozen_features=True,scope='Read-only actual final policies on two initial observations each; excludes other possible causes of update instability.'),indent=2)+'\n')
print(out.read_text())
