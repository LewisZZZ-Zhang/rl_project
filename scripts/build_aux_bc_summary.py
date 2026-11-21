"""Plot all paired seeds for BC, PPO, joint PPO+BC and matched BC continuation."""
import json
from pathlib import Path
import statistics
from write_aux_bc_report import load_final_evidence,KEYS,sha,require
ROOT=Path(__file__).resolve().parents[1]


def draw(evidence,folder):
    """Save the four-condition paired-seed figure, check text bounds, and return plotting metadata."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=evidence['summary']['config'];conditions=evidence['comparison']['conditions']
    means=[100*conditions[k]['mean_success_rate'] for k in KEYS]
    fig,ax=plt.subplots(figsize=(12,6));fig.subplots_adjust(bottom=.30,top=.79,left=.09,right=.98)
    ax.bar(range(4),means,width=.55,color=['#a8cbbb','#d9b4a9','#aac4df','#d6c3e6'],edgecolor='#405563',zorder=2)
    for index,seed in enumerate(cfg['seeds']):
        x=[group+(index-1)*.10 for group in range(4)]
        y=[100*next(r['success_rate'] for r in conditions[k]['seeds'] if r['seed']==seed) for k in KEYS]
        ax.plot(x,y,linewidth=.8,alpha=.35,color=['#126b77','#bd6a2d','#77508c'][index],zorder=3)
        ax.scatter(x,y,s=48,label=f'Seed {seed}',zorder=4,color=['#126b77','#bd6a2d','#77508c'][index],clip_on=False)
    labels=[]
    for group,mean in enumerate(means):
        highest=max(100*r['success_rate'] for r in conditions[KEYS[group]]['seeds'])
        labels.append(ax.text(group,highest+4,f'Mean {mean:.1f}%',ha='center',fontsize=10))
    ax.set_ylim(-4,112);ax.set_yticks(range(0,101,20));ax.set_ylabel('Original-start validation success (%)')
    steps=cfg['steps'];counts=[r['matched_pure_bc_optimizer_steps'] for r in evidence['comparison']['costs']]
    ax.set_xticks(range(4),['Shared initial BC\nHistorical initialization',f'PPO only\n{steps:,} PPO steps',
        f'PPO + 0.1 BC\n{steps:,} PPO steps',f'Matched BC continuation\n{min(counts):,}-{max(counts):,} batches / seed'])
    ax.grid(axis='y',alpha=.2,zorder=0);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncol=3)
    ax.spines[['top','right']].set_visible(False)
    suffix=' (engineering fixture)' if cfg['engineering_smoke'] else ''
    fig.suptitle('Method 16: does continued imitation preserve or improve task performance?'+suffix,fontsize=13)
    fig.text(.09,.16,'Bars: means. Dots and connecting lines: paired seeds, ten original states per seed.',fontsize=9)
    fig.text(.09,.11,'Joint PPO+BC and pure BC reuse the same demonstrations, sampled in exactly the same order.',fontsize=9)
    fig.text(.09,.06,'Pure BC freezes the initial normalization; this is a whole-online-pipeline comparison, not PPO loss alone.',fontsize=9)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    for item in [*labels,*ax.get_xticklabels(),*fig.texts]:
        box=item.get_window_extent(renderer)
        require(bounds.x0<=box.x0<=box.x1<=bounds.x1 and bounds.y0<=box.y0<=box.y1<=bounds.y1,'Four-condition figure text clipped')
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/'four_conditions.png',dpi=180);fig.savefig(folder/'four_conditions.pdf');plt.close(fig)
    return dict(means_percent=means,seeds=cfg['seeds'],engineering_only=cfg['engineering_smoke'],
        condition_order=list(KEYS),text_bounds_checked=True,human_visual_review=False)


def main():
    """Load complete formal auxiliary-BC evidence and save its comparison figure and source metadata."""
    evidence=load_final_evidence()
    if evidence is None:raise ValueError('Require complete formal method16 archive')
    folder=ROOT/'doc/results/aux_bc/publication';result=draw(evidence,folder)
    result['comparison_sha256']=sha(ROOT/'doc/results/aux_bc/final/comparison/summary.json')
    (folder/'four_conditions.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
