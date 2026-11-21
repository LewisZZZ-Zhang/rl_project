"""Append the completed shared-BC learning-rate result without selecting seeds."""
import html
from write_bc_lr_report import load_final_evidence,conclusion


def append_bc_lr_slide(template):
    """Insert the final shared-initialization learning-rate comparison and revise the presentation ledger and conclusion."""
    evidence=load_final_evidence()
    if evidence is None:return template
    s=evidence['summary'];t=evidence['triple']
    rows=''.join(f'<tr><td>{r["seed"]}</td><td>{r["bc_only"]:.0%}</td><td>{r["bc_ppo_lr_3e4"]:.0%}</td><td>{r["bc_ppo_lr_3e5"]:.0%}</td></tr>' for r in t['seeds'])
    decision=conclusion(s,t)
    result=f'相对原学习率：{t["mean_lower_lr_vs_original_lr_difference_pp"]:+.1f} pp；相对 BC-only：{t["mean_lower_lr_vs_bc_difference_pp"]:+.1f} pp。'
    slide="""<section id="s21"><span class="kicker">SAME INITIALIZATION, DIFFERENT PPO RATE</span>
<h2>方法 15：降低学习率能否保留模仿能力</h2>
<div class="columns"><div class="card"><p>直接对照方法 14，复用同一 BC 模型与归一化。</p>
<p>唯一参数变化：PPO lr 3e-4 → 3e-5。</p><p>三个 seed 各 1,003,520 个 PPO 转移。</p>
<p>原始起点、视觉、奖励、KL 与其他设置保持一致。</p><p>本轮新增监督更新：0。</p></div>
<div><table><tr><th>Seed</th><th>BC-only</th><th>lr 3e-4</th><th>lr 3e-5</th></tr>"""+rows+"""</table>
<p class="caption">固定最终模型；全部三个 seed × 十个原始验证初态。</p></div></div>
<p>"""+html.escape(result)+"""</p>
<p class="caption">共享历史成本：6,369 个示范转移与 30,000 次 BC 更新。相同 PPO 步数不等于相同优化次数。</p>
<details><summary>讲稿 · 45 秒</summary>"""+html.escape(decision)+""" 这两个 PPO 组从相同初始化出发，不能把原学习率组误称为从零 PPO。学习率会影响 KL 提前停止和后续探索，不作单一机制的因果归因。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>21 / 22</span></footer></section>

"""
    old='83 次 PPO 研究训练 · 5,715 万 PPO 步 · 369 段原始回放'
    if old not in template:raise ValueError('Missing method14 presentation ledger')
    template=template.replace(old,'86 次 PPO 研究训练 · 6,016 万 PPO 步 · 384 段原始回放',1)
    template=template.replace('目前还没有新学习率的正式结果。','下一页给出新学习率的完整正式对照结果。')
    template=template.replace('<span>21 / 21</span>','<span>22 / 22</span>').replace(' / 21</span>',' / 22</span>')
    before,separator,after=template.partition('<section id="s21">')
    if not separator:raise ValueError('Expected conclusion after method14')
    previous='开抽屉删除塑形未通过；放碗 BC 有部分能力，但接续 PPO 未能保留。'
    if previous not in after:raise ValueError('Missing method14 conclusion')
    if s['stable_pass']:latest='低学习率的共享 BC＋PPO 方案达到稳定门槛；下一步推进任务并安排消融。'
    elif t['mean_lower_lr_vs_bc_difference_pp']<0:latest='降低 PPO 学习率后仍未保留 BC 的平均能力，放碗边界尚未突破。'
    else:latest='低学习率 PPO 尚未稳定通过放碗；继续按行为证据选择下一项改动。'
    after=after.replace(previous,'开抽屉删除塑形未通过。'+latest,1)
    after=after.replace('放碗短、长预算仍全部失败。','早期放碗基线的短、长预算均失败。')
    return before+slide+'<section id="s22">'+after
