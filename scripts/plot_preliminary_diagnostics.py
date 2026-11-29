"""Plot selected preliminary runs without inventing evaluation or optimizer samples."""
import argparse
import csv
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

BIN=16384

def digest(path):
    """Identify exactly which saved source file produced each plotted series."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows, keys):
    """Export the actual plotted values, including source and sample counts."""
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def collect(root, name, run_names, endpoint):
    """Retain only the training trajectory that leads to the selected final model."""
    curves=[];diagnostics=[];sources=[];evaluations=[];discarded=0
    for index,run_name in enumerate(run_names):
        folder=root/'outputs'/run_name;manifest=json.loads((folder/'manifest.json').read_text());cfg=manifest['config']
        lo=manifest.get('resumed_steps',0);hi=endpoint
        if name=='PV02' and index==0:hi=196608
        epsfile=folder/'episodes.jsonl';logfile=folder/'progress.csv'
        episodes=[json.loads(line) for line in epsfile.read_text().splitlines()]
        keep=[e for e in episodes if lo<e['steps']<=hi]
        discarded+=len(episodes)-len(keep)
        assert keep and all(e['initial_state_id'] in range(30) for e in keep)
        edges=list(range(((lo//BIN)+1)*BIN,hi+1,BIN))
        if not edges or edges[-1]!=hi:edges.append(hi)
        left=lo
        for right in edges:
            bucket=[e['r'] for e in keep if left<e['steps']<=right]
            curves.append(dict(segment=index,source_run=run_name,bin_start=left,steps=right,episodes=len(bucket),mean_return=float(np.mean(bucket)) if bucket else None))
            left=right
        rollout=cfg['n_envs']*cfg['ppo']['n_steps'];epochs=cfg['ppo']['n_epochs']
        for row in csv.DictReader(logfile.open()):
            if not row.get('train/approx_kl'):continue
            dump_step=int(float(row['time/total_timesteps']));updates=int(float(row['train/n_updates']))
            assert updates%epochs==0
            update_step=updates//epochs*rollout
            # This SB3 version dumps before train(); optimizer diagnostics lag one rollout.
            assert update_step==dump_step-rollout,(name,dump_step,update_step)
            if not lo<update_step<=hi:continue
            kl=float(row['train/approx_kl']);clip=float(row['train/clip_fraction'])
            assert np.isfinite(kl) and kl>=0 and 0<=clip<=1
            diagnostics.append(dict(segment=index,source_run=run_name,steps=update_step,logged_at_steps=dump_step,approx_kl=kl,clip_fraction=clip,n_updates=updates))
        for path in folder.glob('step*/evaluation/summary.json'):
            ev=json.loads(path.read_text())
            if not lo<ev['steps']<=hi:continue
            assert ev['complete'] and ev['completed_episodes']==30 and ev['frozen_policy_verified'] and ev['frozen_normalization_verified']
            assert [e['initial_state_id'] for e in ev['episodes']]==list(range(30))
            mean=float(np.mean([e['return_value'] for e in ev['episodes']]))
            assert np.isclose(mean,ev['mean_return'])
            evaluations.append(dict(steps=ev['steps'],mean_return=mean,episodes=30,successes=ev['successes'],source=str(path.relative_to(root))))
        sources.append(dict(run=run_name,lower_exclusive=lo,upper_inclusive=hi,episodes_sha256=digest(epsfile),progress_sha256=digest(logfile),manifest_sha256=digest(folder/'manifest.json')))
    evaluations.sort(key=lambda e:e['steps']);diagnostics.sort(key=lambda e:e['steps'])
    assert len({e['steps'] for e in diagnostics})==len(diagnostics)
    assert len(evaluations)==(3 if name=='PV02' else 4 if name=='PV05' else 1)
    assert diagnostics[-1]['steps']==endpoint-4096
    assert sum(e['episodes'] for e in curves)>0
    return dict(id=name,task=cfg['task'],time_cost=cfg['time_cost'],reach_beta=cfg.get('reach_beta',0.),endpoint=endpoint,training=curves,diagnostics=diagnostics,evaluation=evaluations,sources=sources,excluded_episode_records=discarded)


def decorate(ax, run, title, ylabel):
    """Use consistent steps and mark PV02's documented recovery boundary."""
    ax.set(title=f"{run['id']} | {run['task']} drawer | {title}",xlabel='Environment steps (thousands)',ylabel=ylabel,xlim=(0,run['endpoint']/1000*1.02))
    ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    if run['id']=='PV02':ax.axvline(196.608,color='#777777',ls=':',lw=1,label='Recovery at 196,608')


def save(fig, folder, stem, footer):
    """Save a readable raster preview and editable vector PDF for each figure."""
    fig.text(.5,.015,footer,ha='center',fontsize=8,color='#444444');fig.tight_layout(rect=(0,.055,1,1))
    for extension in ['png','pdf']:fig.savefig(folder/f'{stem}.{extension}',dpi=180)
    plt.close(fig)


def main():
    """Read recorded runs only; never evaluate or retrain a policy to fill gaps."""
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path.cwd());args=parser.parse_args();root=args.root
    learn_source=inspect.getsource(OnPolicyAlgorithm.learn);train_source=inspect.getsource(PPO.train)
    assert learn_source.index('self._dump_logs(iteration)')<learn_source.index('self.train()')
    assert 'for epoch in range(self.n_epochs):\n            approx_kl_divs = []' in train_source
    assert '"train/clip_fraction", np.mean(clip_fractions)' in train_source
    summary=json.loads((root/'outputs/preliminary_validation/summary.json').read_text());endpoints={r['id']:r['steps'] for r in summary['rows']}
    selected=json.loads((root/'doc/preliminary_validation/manifest.json').read_text()).get('display_ids',[r['id'] for r in summary['rows']])
    runs=[]
    for row in summary['rows']:
        if row['id'] not in selected:continue
        name=row['id'];final=Path(row['raw_output']);names=[final.name]
        final_config=json.loads((final/'manifest.json').read_text())['config']
        if final_config.get('resume_from'):
            assert name=='PV02'
            names.insert(0,Path(final_config['resume_from']).parent.name)
        runs.append(collect(root,name,names,endpoints[name]))
    assert len(runs)==len(selected)
    kl_max=max(d['approx_kl'] for run in runs for d in run['diagnostics'])*1.08
    out=root/'outputs/preliminary_diagnostics';out.mkdir(parents=True,exist_ok=True);entries=[]
    for run in runs:
        folder=out/run['id'];folder.mkdir(exist_ok=True)
        write_csv(folder/'training_return.csv',run['training'],['segment','source_run','bin_start','steps','episodes','mean_return'])
        write_csv(folder/'evaluation_return.csv',run['evaluation'],['steps','mean_return','episodes','successes','source'])
        write_csv(folder/'optimizer_diagnostics.csv',run['diagnostics'],['segment','source_run','steps','logged_at_steps','approx_kl','clip_fraction','n_updates'])
        (folder/'data.json').write_text(json.dumps(run,indent=2)+'\n')
        fig,ax=plt.subplots(figsize=(8,4.8))
        for segment in sorted(set(p['segment'] for p in run['training'])):
            points=[p for p in run['training'] if p['segment']==segment]
            ax.plot([p['steps']/1000 for p in points],[p['mean_return'] if p['mean_return'] is not None else np.nan for p in points],color='#2673a6',lw=1.8,label='Training: mean completed-episode return' if segment==0 else None)
        ev=run['evaluation'];ax.plot([p['steps']/1000 for p in ev],[p['mean_return'] for p in ev],color='#c6642a',marker='o',markersize=7,ls='--' if len(ev)>1 else 'None',lw=1.3,label=f'Deterministic evaluation: {len(ev)} recorded point(s)')
        decorate(ax,run,'Training and evaluation reward','Mean undiscounted episode return');ax.legend(fontsize=8)
        save(fig,folder,'reward',f'n=1; training bins: {BIN:,} steps (final bin may be shorter); eval: IDs 0-29, 30 episodes.\n'+('Evaluation exists only at the endpoint; no intermediate values inferred.' if len(ev)==1 else 'Dashed lines connect measured eval points only; no additional evaluations.'))
        for key,stem,title,ylabel in [('approx_kl','approx_kl','Approximate KL','Approximate KL (dimensionless)'),('clip_fraction','clip_fraction','Clip fraction','Ratios outside [0.8, 1.2] (%)')]:
            fig,ax=plt.subplots(figsize=(8,4.8))
            for segment in sorted(set(p['segment'] for p in run['diagnostics'])):
                points=[p for p in run['diagnostics'] if p['segment']==segment]
                scale=100 if key=='clip_fraction' else 1
                ax.plot([p['steps']/1000 for p in points],[scale*p[key] for p in points],color='#2673a6',lw=1.2,label='Recorded optimizer updates' if segment==0 else None)
            decorate(ax,run,title,ylabel);ax.set_ylim(0,100 if key=='clip_fraction' else kl_max);ax.legend(fontsize=8)
            metric='Mean minibatch KL in final executed epoch.' if key=='approx_kl' else 'Mean over all minibatches/epochs; not the fraction of zero gradients.'
            save(fig,folder,stem,f'n=1; clip=0.2; no smoothing or uncertainty band. {metric}\nDiagnostics aligned to update steps; last update was not flushed to the saved CSV.')
        entries.append(dict(id=run['id'],task=run['task'],time_cost=run['time_cost'],reach_beta=run['reach_beta'],endpoint=run['endpoint'],training_bins=len(run['training']),training_episodes=sum(p['episodes'] for p in run['training']),evaluation_points=len(run['evaluation']),diagnostic_points=len(run['diagnostics']),last_diagnostic_step=run['diagnostics'][-1]['steps'],excluded_episode_records=run['excluded_episode_records'],sources=run['sources']))
    manifest=dict(experiments=entries,figure_count=3*len(runs),formats=['png','pdf'],training_bin_steps=BIN,clip_range=.2,n_training_seeds=1,evaluation_initial_states=list(range(30)),sb3_source_sha256={'learn':hashlib.sha256(learn_source.encode()).hexdigest(),'train':hashlib.sha256(train_source.encode()).hexdigest()},diagnostic_alignment='train/n_updates / n_epochs * rollout_size == logged timestep - rollout_size',kl_statistic='mean minibatch estimate in last executed epoch, measured before each minibatch update',clip_statistic='mean abs(ratio-1)>0.2 fraction over all minibatches and epochs',missing_final_update='Not flushed by SB3; never reconstructed',pv02='original data <=196608 plus recovery data >196608; discarded original tail excluded')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert all(len(list((out/run['id']).glob('*.png')))==3 and len(list((out/run['id']).glob('*.pdf')))==3 for run in runs)
    print(json.dumps(dict(figures=3*len(runs),experiments=len(runs),output=str(out),maximum_recorded_kl=kl_max/1.08)))

if __name__=='__main__':main()
