"""Add the final doubled-budget result only after complete five-condition evidence."""
import html
from write_budget_report import load_final_evidence,conclusion,KEYS


def append_budget_slide(template):
    """Insert the verified five-condition budget comparison and account for all repeated training prefixes."""
    evidence=load_final_evidence()
    if evidence is None:return template
    s=evidence['summary'];c=evidence['comparison'];cfg=s['config'];rows=''
    for seed in cfg['seeds']:
        values=[next(r['success_rate'] for r in c['conditions'][k]['seeds'] if r['seed']==seed) for k in KEYS]
        rows+='<tr><td>'+str(seed)+'</td>'+''.join(f'<td>{v:.0%}</td>' for v in values)+'</tr>'
    rows+='<tr><th>平均</th>'+''.join(f"<th>{c['conditions'][k]['mean_success_rate']:.1%}</th>" for k in KEYS)+'</tr>'
    delta=c['differences']['long_ppo_bc_minus_short_ppo_bc']['mean_difference_pp']
    matched=c['differences']['long_ppo_bc_minus_long_matched_bc']['mean_difference_pp']
    slide='<section id="s23"><span class="kicker">SAME METHOD, DOUBLED BUDGET</span><h2>方法17：增加预算能否跨过边界</h2><p>同一初始化、模型、奖励与0.1×BC损失。每种子从1,003,520增至2,007,040步，三个原预算前缀精确复现。</p><table><tr><th>Seed</th><th>共享BC</th><th>短PPO＋BC</th><th>长PPO＋BC</th><th>短纯BC</th><th>长纯BC</th></tr>{rows}</table><p>长组相对短组：<strong>{delta:+.1f} pp</strong>；相对长匹配纯BC：<strong>{matched:+.1f} pp</strong>。</p><p class="caption">新增6,021,120个PPO转移，包含全部重复前缀。两种预算分别匹配纯BC监督曝光；这是资源对照，归一化差异不支持PPO损失的独立归因。</p><details><summary>讲稿 · 45 秒</summary>{decision} 保留全部固定最终模型，不以中途最佳检查点或单段视频作为主要结果。</details><footer><span>Native 5090 · PPO × LIBERO</span><span>23 / 24</span></footer></section>\n\n'.format(rows=rows,delta=delta,matched=matched,decision=html.escape(conclusion(evidence)))
    old='89 次 PPO 研究训练 · 6,317 万 PPO 步 · 405 段原始回放'
    if old not in template:raise ValueError('Missing method16 presentation ledger')
    template=template.replace(old,'92 次 PPO 研究训练 · 6,919 万 PPO 步 · 432 段原始回放',1)
    template=template.replace('<span>23 / 23</span>','<span>24 / 24</span>').replace(' / 23</span>',' / 24</span>')
    before,separator,after=template.partition('<section id="s23">')
    if not separator:raise ValueError('Expected final conclusion after method16')
    old='持续BC约束的联合训练尚未稳定完成放碗；依据匹配纯BC对照和行为诊断选择下一项改动。'
    if old not in after:raise ValueError('Missing published method16 conclusion')
    latest=('延长相同方法的训练预算后达到稳定门槛，可推进任务并检验组件必要性。' if s['stable_pass'] else
        '延长相同方法的训练预算后仍未稳定完成放碗；下一项改动由完整对照和失败阶段决定。')
    after=after.replace(old,latest,1)
    return before+slide+'<section id="s24">'+after
