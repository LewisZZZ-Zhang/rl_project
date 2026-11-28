"""Audit completed preliminary evaluations and export portable evidence and figures."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUNS = {
 'PV01':['pv01_seed1201_v1'],
 'PV02':['pv02_seed1201_v1','pv02_seed1201_recovery_v2'],
 'PV03':['pv03_seed1201_v1'],
 'PV04':['pv04_seed1201_v1'],
 'PV05':['pv05_seed1201_v1'],
 'PV06':['pv06_seed1201_v2'],
 'PV04A':['pv04a_seed1201_v1'],
 'PV05A':['pv05a_seed1201_v1'],
 'PV06A':['pv06a_seed1201_v2'],
}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.cwd());parser.add_argument('--allow-incomplete',action='store_true');args=parser.parse_args()
 root=args.root;out=root/'outputs/preliminary_validation';out.mkdir(parents=True,exist_ok=True)
 rows=[];total=0
 for name,runs in RUNS.items():
  final=root/'outputs'/runs[-1]
  complete=(final/'complete.json').exists() or (name=='PV02' and (final/'adaptive_confirmation_result.json').exists())
  if not complete:
   assert args.allow_incomplete,name+' is incomplete'
   continue
  config=json.loads((final/'manifest.json').read_text())['config'];c=config['time_cost'];evaluations=[]
  for run in runs:
   folder=root/'outputs'/run
   for path in sorted(folder.glob('step*/evaluation/summary.json')):
    s=json.loads(path.read_text());assert s['complete'] and s['frozen_policy_verified'] and s['frozen_normalization_verified']
    assert [e['initial_state_id'] for e in s['episodes']]==list(range(30))
    dest=out/name/path.parent.parent.name;dest.mkdir(parents=True,exist_ok=True)
    peak=0.
    for e in s['episodes']:
     trace=path.parent/e['trace'];z=np.load(trace)
     assert all(np.isfinite(z[k]).all() for k in z.files)
     assert len(z['reward'])==e['steps'] and 1<=e['steps']<=config['horizon']
     assert bool(e['success']) != bool(e['timeout'])
     assert e['success'] or e['steps']==config['horizon']
     base=np.diff(np.r_[0.,z['progress']])*config.get('alpha',1.)-c
     if config.get('reach_beta',0.):
      beta=config['reach_beta'];gamma=config['ppo']['gamma'];phis=z['shaping_potential']
      assert len(phis)==e['steps']+1
      assert np.allclose(z['base_reward'],base,atol=1e-8)
      assert np.allclose(z['reach_reward'],beta*(gamma*phis[1:]-phis[:-1]))
      assert np.allclose(z['reward'],base+z['reach_reward'])
      assert np.isclose(np.dot(gamma**np.arange(e['steps']),z['reach_reward']),beta*(-phis[0]+gamma**e['steps']*phis[-1]))
      assert (phis[-1]==0) if e['success'] else (phis[-1]>0)
     else:assert np.allclose(z['reward'],base,atol=1e-8)
     assert abs(z['reward'].sum()-e['return_value'])<1e-6
     # Env verified native done==check_success during rollout; also audit final joint predicate.
     assert bool(z['q'][-1]>0 if config['task']=='close' else z['q'][-1]<-.14)==e['success']
     assert (path.parent/e['video']).stat().st_size>1000
     peak=max(peak,float(z['progress'].max()))
     shutil.copy2(trace,dest/e['trace'])
     if e['initial_state_id']==0 or (name=='PV01' and not e['success']):
      demos=out/'demos';demos.mkdir(exist_ok=True)
      shutil.copy2(path.parent/e['video'],demos/f'{name}_step{s["steps"]}_state{e["initial_state_id"]:02d}.mp4')
    assert sum(e['success'] for e in s['episodes'])==s['successes']
    assert s['success_rate']==s['successes']/30
    shutil.copy2(path,dest/'summary.json')
    first_started=json.loads((root/'outputs'/runs[0]/'manifest.json').read_text())['start_time']
    evaluations.append(dict(wall_hours_since_first_launch=(path.stat().st_mtime-first_started)/3600,steps=s['steps'],successes=s['successes'],success_rate=s['success_rate'],mean_return=s['mean_return'],eval_seconds=s['elapsed_seconds'],mean_success_steps=float(np.mean([e['steps'] for e in s['episodes'] if e['success']])) if s['successes'] else None,max_progress=peak,original_path=str(path)))
    total+=30
   for file in ['manifest.json','complete.json','adaptive_confirmation.json','adaptive_confirmation_result.json','interruption.json']:
    if (folder/file).exists():
     dst=out/name/run;dst.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/file,dst/file)
  evaluations.sort(key=lambda x:x['steps']);latest=evaluations[-1]
  eps=[json.loads(x) for x in (final/'episodes.jsonl').read_text().splitlines()]
  # PV02 original includes discarded post-checkpoint work: never merge these as effective training.
  rows.append(dict(id=name,task=config['task'],time_cost=c,reach_beta=config.get('reach_beta',0.),**latest,evaluations=evaluations,training_episodes_in_final_run=len(eps),training_successes_in_final_run=sum(e['is_success'] for e in eps),positive_terminal_progress_episodes=sum(e['progress']>0 for e in eps),max_terminal_progress=max(e['progress'] for e in eps),training_initial_ids=sorted(set(e['initial_state_id'] for e in eps)),training_statistics_scope='recovery segment only' if name=='PV02' else 'full run',raw_output=str(final)))
  assert rows[-1]['training_initial_ids']==list(range(30))
 payload=dict(scope='preliminary n=1; evaluation IDs0..29 only; heldout30..49 untouched',rows=rows,completed_conditions=len(rows),audited_evaluation_episodes=total,all_rewards_and_native_final_joint_predicates_verified=True,all_video_files_present=True)
 (out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
 with (out/'endpoints.csv').open('w') as f:
  keys=['id','task','time_cost','reach_beta','steps','successes','success_rate','mean_return','mean_success_steps'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
 for task,ax in zip(['close','open'],axes):
  subset=[r for r in rows if r['task']==task]
  ax.bar([r['id']+'\nc='+str(r['time_cost']) for r in subset],[100*r['success_rate'] for r in subset],color='#3975a3')
  for i,r in enumerate(subset):ax.text(i,100*r['success_rate']+2,str(r['successes'])+'/30',ha='center')
  ax.set(title=task+' drawer: endpoint, n=1',ylabel='Official success rate (%)',ylim=(0,115));ax.spines[['top','right']].set_visible(False)
 fig.savefig(out/'endpoints.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
 for col,name in enumerate(['PV02','PV05']):
  row=next(r for r in rows if r['id']==name);ev=row['evaluations'];x=[e['steps']/1000 for e in ev]
  for ax,key,label in [(axes[0,col],'success_rate','Official success rate'),(axes[1,col],'mean_return','Mean evaluation return')]:
   ax.plot(x,[e[key] for e in ev],marker='o');ax.set(xlabel='Training environment steps (thousands)',ylabel=label,title=name+' '+row['task']+' drawer, c=0.001');ax.grid(alpha=.2)
  axes[0,col].set_ylim(-.05,1.05)
 fig.suptitle('30 fixed training-pool initial states per point; PV02 recovered and final point moved earlier')
 fig.savefig(out/'baseline_curves.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
 costs=[.0001,.001,.003];x=np.arange(3);by_id={r['id']:r for r in rows}
 ax.bar(x-.18,[100*by_id[n]['success_rate'] for n in ['PV04','PV05','PV06']],.36,label='Progress only',color='#8997a5')
 for i,name in enumerate(['PV04A','PV05A','PV06A']):
  if name in by_id:
   r=by_id[name];ax.bar(i+.18,100*r['success_rate'],.36,color='#3975a3',label='Add handle shaping' if i==0 else None)
   ax.text(i+.18,100*r['success_rate']+2,str(r['successes'])+'/30',ha='center')
  else:ax.text(i+.18,3,'Pending',ha='center',rotation=45,color='#666666')
  ax.text(i-.18,2,'0/30',ha='center')
 ax.set(xticks=x,xticklabels=['c='+str(c) for c in costs],ylabel='Official success rate (%)',ylim=(0,115),title='Open drawer: matched 786,432 steps, n=1 per condition');ax.legend()
 fig.savefig(out/'handle_ablation.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,name in zip(axes,['PV02','PV05']):
  row=by_id[name];ev=row['evaluations'];ax.plot([e['wall_hours_since_first_launch'] for e in ev],[e['success_rate'] for e in ev],marker='o')
  ax.set(title=name+' '+row['task']+' drawer',xlabel='Wall hours since first launch',ylabel='Official success rate',ylim=(-.05,1.05));ax.grid(alpha=.2)
 fig.suptitle('Includes evaluation, interruptions and recovery waits; not isolated training time')
 fig.savefig(out/'baseline_walltime.png',dpi=180);plt.close(fig)
 print(json.dumps(dict(completed_conditions=len(rows),audited_episodes=total,output=str(out))))

if __name__=='__main__':main()
