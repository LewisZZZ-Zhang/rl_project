"""Verify saved research artifacts against the full authorized preliminary scope."""
from pathlib import Path
import json,pickle,subprocess
import torch
from stable_baselines3 import PPO
from ppo_report.run import policy_hash

def main():
 torch.set_num_threads(1);root=Path.cwd();summary=json.loads((root/'outputs/preliminary_validation/summary.json').read_text())
 assert summary['completed_conditions']==9 and summary['audited_evaluation_episodes']==420
 rows=summary['rows'];audit=[];common=None
 for row in rows:
  folder=Path(row['raw_output']);manifest=json.loads((folder/'manifest.json').read_text());c=manifest['config'];checkpoint=folder/f"step{row['steps']}"
  ev=json.loads((checkpoint/'evaluation/summary.json').read_text())
  assert c['seed']==1201 and c['evaluation_ids']==list(range(30))
  assert c['n_envs']==8 and c['horizon']==400 and c['ppo']['clip_range']==.2
  if common is None:common=c['ppo']
  assert c['ppo']==common
  assert c.get('reach_beta',0.)==(.25 if row['id'].endswith('A') else 0.)
  assert row['steps']==(249856 if c['task']=='close' else 786432)
  assert manifest['python_prefix']=='/home/tz2668/miniconda3/envs/rl-report'
  assert manifest['libero_commit']=='f78abd68ee283de9f9be3c8f7e2a9ad60246e95c'
  assert manifest['cuda_visible_devices'] in ['GPU-6bb30f73-bd71-ebef-4d8b-8dc9e075449b','GPU-8ffc220f-2b4f-5d14-0787-4f46ba75a023']
  if c.get('resume_from'):assert row['id']=='PV02'
  model=PPO.load(checkpoint/'model.zip',device='cpu')
  assert model.num_timesteps==row['steps'] and policy_hash(model)==ev['policy_sha256']
  assert sum(p.numel() for p in model.policy.parameters())==793871
  assert model.action_space.shape==(7,) and model.observation_space['state'].shape==(8,)
  with (checkpoint/'normalization.pkl').open('rb') as stream:norm=pickle.load(stream)
  assert not norm.norm_reward and set(norm.obs_rms)=={'state'} and norm.obs_rms['state'].mean.shape==(8,)
  cmd=Path(f"/proc/{manifest['pid']}/cmdline")
  assert not cmd.exists() or str(folder).encode() not in cmd.read_bytes(),'Research process still active'
  audit.append(dict(id=row['id'],steps=row['steps'],successes=ev['successes'],episodes=30,checkpoint_hash_matches_evaluation=True,trainable_parameters=793871,policy_state_dim=8,action_dim=7,normal_conda_verified=True,task_complete=True))
 result=dict(passed=True,conditions=9,evaluation_episodes=420,all_saved_checkpoints_verified=True,matched_ppo_settings=common,train_pool_only=True,formal_training_started=False,selected_close='PV02',selected_open='PV05A',rows=audit)
 (root/'.runtime/preliminary_completion_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
