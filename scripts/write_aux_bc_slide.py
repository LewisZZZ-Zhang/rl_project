"""Append method16's four-condition result only after the formal evidence gate."""
import html
from write_aux_bc_report import load_final_evidence,conclusion,KEYS


def append_aux_bc_slide(template):
    """Return a template containing the verified M16 four-condition comparison, ledger, and conclusion."""
    evidence=load_final_evidence()
    if evidence is None:return template
    s=evidence['summary'];c=evidence['comparison'];cfg=s['config']
    rows=''
    for seed in cfg['seeds']:
        values=[next(r['success_rate'] for r in c['conditions'][k]['seeds'] if r['seed']==seed) for k in KEYS]
        rows+='<tr><td>'+str(seed)+'</td>'+''.join(f'<td>{v:.0%}</td>' for v in values)+'</tr>'
    rows+='<tr><th>平均</th>'+''.join(f"<th>{c['conditions'][k]['mean_success_rate']:.1%}</th>" for k in KEYS)+'</tr>'
    delta=c['differences']['ppo_plus_bc_minus_matched_bc_continuation']['mean_difference_pp']
    total=sum(r['joint_optimizer_steps'] for r in c['costs'])
    slide='<section id="s22"><span class="kicker">CONTINUED IMITATION, MATCHED SUPERVISION</span>\n<h2>方法16：持续BC约束能否保留技能</h2>\n<p>直接对照方法15：同一初始化和低学习率，增加固定0.1×BC损失。三个种子各完成{steps:,}个PPO转移。</p>\n<table><tr><th>Seed</th><th>共享BC</th><th>PPO</th><th>PPO＋BC</th><th>匹配纯BC续训</th></tr>{rows}</table>\n<p>相对匹配纯BC续训：<strong>{delta:+.1f} pp</strong>。联合组共{total:,}个实际监督批次；纯BC对照逐批匹配采样序列。</p>\n<p class="caption">纯BC不做PPO交互，保持初始归一化。这比较整个在线训练流程，不能单独归因于PPO损失。额外监督计算单列。</p>\n<details><summary>讲稿 · 45 秒</summary>{decision} 原始验证初态反复用于迭代，只支持探索性比较。视频固定首个种子和场景，不能替代全部种子的结果。</details>\n<footer><span>Native 5090 · PPO × LIBERO</span><span>22 / 23</span></footer></section>\n\n'.format(steps=cfg['steps'],rows=rows,delta=delta,total=total,decision=html.escape(conclusion(evidence)))
    old='86 次 PPO 研究训练 · 6,016 万 PPO 步 · 384 段原始回放'
    if old not in template:raise ValueError('Missing method15 presentation ledger')
    template=template.replace(old,'89 次 PPO 研究训练 · 6,317 万 PPO 步 · 405 段原始回放',1)
    template=template.replace('<span>22 / 22</span>','<span>23 / 23</span>').replace(' / 22</span>',' / 23</span>')
    before,separator,after=template.partition('<section id="s22">')
    if not separator:raise ValueError('Expected final conclusion after method15')
    old='降低 PPO 学习率后仍未保留 BC 的平均能力，放碗边界尚未突破。'
    if old not in after:raise ValueError('Missing published method15 conclusion')
    if s['stable_pass']:
        latest='持续BC约束的联合训练达到预定稳定门槛；与纯BC续训的差异仍需单独判断。'
    else:
        latest='持续BC约束的联合训练尚未稳定完成放碗；依据匹配纯BC对照和行为诊断选择下一项改动。'
    after=after.replace(old,latest,1)
    return before+slide+'<section id="s23">'+after
