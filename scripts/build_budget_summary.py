"""Plot all paired seeds for BC, PPO, joint PPO+BC and matched BC continuation."""
import json
from pathlib import Path
import statistics
from write_budget_report import load_final_evidence,KEYS,sha,require
ROOT=Path(__file__).resolve().parents[1]


def draw(evidence,folder):
    """Save the five-condition budget figure, check text bounds, and return paired-seed plotting metadata."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=evidence['summary']['config'];conditions=evidence['comparison']['conditions']
    means=[100*conditions[k]['mean_success_rate'] for k in KEYS]
    fig,ax=plt.subplots(figsize=(14,6.4));fig.subplots_adjust(bottom=.30,top=.79,left=.09,right=.98)
    ax.bar(range(5),means,width=.55,color=['#a8cbbb','#c4d5e5','#78a5cb','#e2d6eb','#b59dcd'],edgecolor='#405563',zorder=2)
    for index,seed in enumerate(cfg['seeds']):
        x=[group+(index-1)*.10 for group in range(5)]
        y=[100*next(r['success_rate'] for r in conditions[k]['seeds'] if r['seed']==seed) for k in KEYS]
        ax.plot(x,y,linewidth=.8,alpha=.35,color=['#126b77','#bd6a2d','#77508c'][index],zorder=3)
        ax.scatter(x,y,s=48,label=f'Seed {seed}',zorder=4,color=['#126b77','#bd6a2d','#77508c'][index],clip_on=False)
    labels=[]
    for group,mean in enumerate(means):
        highest=max(100*r['success_rate'] for r in conditions[KEYS[group]]['seeds'])
        labels.append(ax.text(group,highest+4,f'Mean {mean:.1f}%',ha='center',fontsize=10))
    ax.set_ylim(-4,112);ax.set_yticks(range(0,101,20));ax.set_ylabel('Original-start validation success (%)')
    steps=cfg['steps'];counts=[r['matched_pure_bc_optimizer_steps'] for r in evidence['comparison']['costs']]
    short=cfg['budget_extension']['prefix_steps']
    old_counts=[r['short_pure_bc_optimizer_steps'] for r in evidence['comparison']['costs']]
    ax.set_xticks(range(5),['Shared initial BC\nHistorical initialization',f'Short PPO + BC\n{short:,} PPO steps',
        f'Long PPO + BC\n{steps:,} PPO steps',f'Short matched pure BC\n{min(old_counts):,}-{max(old_counts):,} batches',
        f'Long matched pure BC\n{min(counts):,}-{max(counts):,} batches'])
    ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncol=3)
    ax.spines[['top','right']].set_visible(False)
    suffix=' (engineering fixture)' if cfg['engineering_smoke'] else ''
    fig.suptitle('Method 17: identical learning method, doubled interaction budget'+suffix,fontsize=13)
    fig.text(.09,.16,'Bars: means. Dots and connecting lines: paired seeds, ten original states per seed.',fontsize=9)
    fig.text(.09,.11,'Each PPO+BC budget has its own pure-BC control, matched to every actual demonstration batch.',fontsize=9)
    fig.text(.09,.06,'Pure BC freezes the initial normalization; this is a whole-online-pipeline comparison, not PPO loss alone.',fontsize=9)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    for item in [*labels,*ax.get_xticklabels(),*fig.texts]:
        box=item.get_window_extent(renderer)
        require(bounds.x0<=box.x0<=box.x1<=bounds.x1 and bounds.y0<=box.y0<=box.y1<=bounds.y1,'Five-condition figure text clipped')
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'five_conditions.png',dpi=180);fig.savefig(folder/'five_conditions.pdf');plt.close(fig)
    return dict(means_percent=means,seeds=cfg['seeds'],engineering_only=cfg['engineering_smoke'],
        condition_order=list(KEYS),text_bounds_checked=True,human_visual_review=False)


def main():
    """Load complete formal doubled-budget evidence and save its figure and comparison-source metadata."""
    evidence=load_final_evidence()
    if evidence is None:raise ValueError('Require complete formal doubled-budget archive')
    folder=ROOT/'doc/results/aux_bc_budget/publication';result=draw(evidence,folder)
    result['comparison_sha256']=sha(ROOT/'doc/results/aux_bc_budget/final/comparison/summary.json')
    (folder/'five_conditions.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
