"""Insert the completed BC/PPO contribution study into the presentation."""
from write_bc_report import load_final_evidence


def append_bc_slide(template):
    """Insert the completed from-scratch PPO, BC-only, and BC-then-PPO comparison before the conclusion."""
    evidence=load_final_evidence()
    if evidence is None:return template
    rows=''.join(f'<tr><td>{r["seed"]}</td><td>{r["from_scratch_ppo"]:.0%}</td><td>{r["bc_only"]:.0%}</td><td>{r["bc_then_ppo"]:.0%}</td></tr>' for r in evidence['triple']['seeds'])
    delta=evidence['triple']['mean_ppo_after_bc_difference_pp']
    slide='''<section id="s20"><span class="kicker">INITIALIZATION AND RETENTION</span>
<h2>方法 14：BC 已有部分能力，PPO 后退化</h2>
<div class="columns"><div class="card"><p>返回放碗，直接对照方法 11。</p>
<p>先模仿 29 条成功训练轨迹，固定 10,000 次监督更新。</p>
<p>保存独立 BC-only，再接续 1,003,520 个 PPO 转移。</p>
<p>原始起点、八维状态、双 CNN、奖励与 PPO 设置保持一致。</p></div>
<div><table><tr><th>Seed</th><th>从零 PPO</th><th>BC-only</th><th>BC＋PPO</th></tr>'''+rows+'''</table>
<p class="caption">三个 seed；十个原始验证初态。固定最终模型。</p></div></div>
<p>'''+f'接续 PPO 的平均变化：{delta:.1f} 个百分点。下一轮检验更保守更新能否保留能力。'+'''</p>
<p class="caption">BC 前后为同一初始化的配对快照；6,369 个共享示范和监督更新是额外成本。</p>
<details><summary>讲稿 · 45 秒</summary>模仿获得部分能力，但尚未稳定通过。原 PPO 设置接续后最终全零，所以需要把模仿与强化学习的贡献分开。下一轮复用完全相同的初始化，只降低 PPO 学习率；目前还没有新学习率的正式结果。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>20 / 21</span></footer></section>

'''
    template=template.replace('80 次研究训练 · 5,414 万 PPO 步 · 348 段原始回放','83 次 PPO 研究训练 · 5,715 万 PPO 步 · 369 段原始回放')
    template=template.replace('尚未得到 BC 或 BC＋PPO 结果。','下一页给出随后完成的 BC 与 BC＋PPO 结果。')
    template=template.replace('开抽屉删除塑形未通过；返回放碗准备示范初始化对照。','开抽屉删除塑形未通过；放碗 BC 有部分能力，但接续 PPO 未能保留。')
    template=template.replace('<span>20 / 20</span>','<span>21 / 21</span>').replace(' / 20</span>',' / 21</span>')
    before,separator,after=template.partition('<section id="s20">')
    if not separator:raise ValueError('Expected conclusion after sparse-KL study')
    return before+slide+'<section id="s21">'+after
