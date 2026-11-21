"""Build repository-local presentation slides from audited study tables."""

import csv
import html
import json
from pathlib import Path
import statistics

from write_siglip_report import append_siglip_results
from write_gsde_report import append_gsde_results
from write_squashed_gsde_report import load_final_evidence, conclusion
from write_siglip_resolution_report import load_final_evidence as resolution_evidence, conclusion as resolution_conclusion
from write_grasp_pose_report import load_final_evidence as pose_evidence, conclusion as pose_conclusion
from write_curriculum_report import load_final_evidence as curriculum_evidence, conclusion as curriculum_conclusion


ROOT = Path(__file__).resolve().parents[1]


def append_curriculum_slide(template):
    """Insert the verified curriculum-initialization result, or keep the template when no final evidence exists."""
    data=curriculum_evidence()
    if data is None:return template
    summary=data['summary'];message=curriculum_conclusion(summary)
    rows=''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                 f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in data['comparison']['seeds'])
    extra=sum(r['training_initialization']['teacher_steps'] for r in summary['seeds'])
    original=sum(r['training_initialization']['original_start_successes'] for r in summary['seeds'])
    assisted=sum(r['training_initialization']['assisted_start_successes'] for r in summary['seeds'])
    slide='''<section id="s18"><span class="kicker">TRAINING INITIALIZATION</span>
<h2>方法 12：从辅助起点退回完整任务</h2>
<div class="columns"><div class="card"><p>直接对照方法 11，保持 CNN、奖励与 PPO。</p>
<p>前缀：200 → 160 → 100 → 40 → 0 步。</p><p>前四段每次重置保留 20% 原始起点。</p>
<p>最后一段全部原始起点；不筛除失败初态。</p><p>最终验证与录像始终没有教师前缀。</p></div>
<div><table><tr><th>Seed</th><th>方法 11</th><th>课程初始化</th></tr>'''+rows+'''</table>
<p class="caption">原始验证初态上的固定预算最终成功率。</p></div></div>
<p>'''+f'最终均值 {100*summary["mean_success_rate"]:.1f}%；原始起点训练成功 {original:,}，辅助起点 {assisted:,}。'+'''</p>
<p class="caption">'''+f'额外教师动作 {extra:,} 步，不计入 PPO 转移；相同 learner 预算不等于相同仿真成本。'+'''</p>
<details><summary>讲稿 · 50 秒</summary>'''+message+''' 课程起点使用物体真值，教师动作仅在 reset 中执行。辅助起点成功、额外成本与完整任务验证分开报告；不能仅由成功数判断学习迁移。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>18 / 19</span></footer></section>

'''
    template=template.replace('74 次研究训练 · 4,812 万训练步 · 318 段原始回放',
                              '77 次研究训练 · 5,113 万 PPO 步 · 333 段原始回放')
    template=template.replace('<span>18 / 18</span>','<span>19 / 19</span>').replace(' / 18</span>',' / 19</span>')
    before,separator,after=template.partition('<section id="s18">')
    if not separator:raise ValueError('Expected conclusion after method-11 comparison')
    for old in ('碗边抓取位姿奖励达到最终跨 seed 稳定标准，支持继续推进任务难度。',
                '碗边抓取位姿奖励出现预定可行检查点，但最终组尚未稳定通过。',
                '碗边抓取位姿奖励未跨过放碗边界；可执行的脚本抓取没有自动转化为 PPO 放置能力。'):
        after=after.replace(old,message)
    return before+slide+'<section id="s19">'+after


def append_grasp_pose_slide(template):
    """Insert the verified grasp-pose reward comparison and update slide navigation and totals."""
    data=pose_evidence()
    if data is None:return template
    summary=data['summary']
    rows=''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                 f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in data['comparison']['seeds'])
    result=(f'最终均值 {100*summary["mean_success_rate"]:.1f}% ± {100*summary["sample_std_success_rate"]:.1f} 个百分点；'
            f'训练成功 {sum(r["training_successes"] for r in summary["seeds"]):,}/'
            f'{sum(r["training_episodes"] for r in summary["seeds"]):,} 回合。')
    message=pose_conclusion(summary)
    slide='''<section id="s17"><span class="kicker">GRASP POSE REWARD</span>
<h2>方法 11：从碗底原点到碗边抓取位姿</h2>
<div class="columns"><div class="card"><p>直接对照方法 6 的抓取/抬升奖励。</p>
<p>仅替换权重 0.20 的接近项。</p><p>引导到碗边，并对齐向下抓取朝向。</p>
<p>同 8 维状态、双路 CNN 与 PPO。</p><p>三 seed 各百万步，原生成功条件不变。</p></div>
<div><table><tr><th>Seed</th><th>原点接近</th><th>碗边位姿</th></tr>'''+rows+'''</table>
<p class="caption">固定预算最终模型；工程脚本不计入成绩。</p></div></div>
<p>'''+result+'''</p><p class="caption">位置与朝向共同改变；任务特定奖励，不证明跨布局泛化。</p>
<details><summary>讲稿 · 50 秒</summary>'''+message+''' 工程脚本只用于确认抓取几何，没有作为 PPO 的示范或策略输入。以最终任务成功和全 seed 行为证据判断方法。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>17 / 18</span></footer></section>

'''
    template=template.replace('71 次研究训练 · 4,511 万训练步 · 303 段原始回放',
                              '74 次研究训练 · 4,812 万训练步 · 318 段原始回放')
    template=template.replace('<span>17 / 17</span>','<span>18 / 18</span>').replace(' / 17</span>',' / 18</span>')
    before,separator,after=template.partition('<section id="s17">')
    if not separator:raise ValueError('Expected conclusion after resolution comparison')
    for old in ('原生 224 SigLIP 达到最终跨 seed 稳定标准，支持继续推进任务难度。',
                '原生 224 SigLIP 出现预定可行检查点，但最终组尚未稳定通过。',
                '原生 224 SigLIP 未跨过放碗边界；当前结果不支持仅提高相机分辨率就能解决任务。'):
        after=after.replace(old,message)
    return before+slide+'<section id="s18">'+after


def append_siglip_resolution_slide(template):
    """Insert the final native-camera-resolution comparison when complete evidence is available."""
    data = resolution_evidence()
    if data is None:
        return template
    summary = data['summary']
    rows = ''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                   f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in data['comparison']['seeds'])
    message = resolution_conclusion(summary)
    result = (f'最终均值 {100*summary["mean_success_rate"]:.1f}% ± {100*summary["sample_std_success_rate"]:.1f} 个百分点；'
              f'训练成功 {sum(r["training_successes"] for r in summary["seeds"]):,}/'
              f'{sum(r["training_episodes"] for r in summary["seeds"]):,} 回合。')
    slide = '''<section id="s16"><span class="kicker">CAMERA RESOLUTION</span>
<h2>方法 10：SigLIP 的原生相机分辨率</h2>
<div class="columns"><div class="card"><p>直接对照方法 7 的冻结 SigLIP。</p>
<p>原生渲染 84×84 → 224×224。</p><p>两组编码器输入均为 224×224。</p>
<p>同权重、读出、奖励和 PPO 参数。</p><p>8 维自身状态；每 seed 百万步。</p></div>
<div><table><tr><th>Seed</th><th>84 原图</th><th>原生 224</th></tr>''' + rows + '''</table>
<p class="caption">三个独立训练种子的最终原生验证。</p></div></div>
<p>''' + result + '''</p><p class="caption">只提高原始视觉采样尺寸；模型容量不变，清晰度不等于任务能力。</p>
<details><summary>讲稿 · 50 秒</summary>''' + message + ''' 分辨率变化不排除空间读出、奖励或探索瓶颈。仍使用固定预算最终验证，保留所有失败和中间录像。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>16 / 17</span></footer></section>

'''
    template = template.replace('68 次研究训练 · 4,210 万训练步 · 288 段原始回放',
                                '71 次研究训练 · 4,511 万训练步 · 303 段原始回放')
    template = template.replace('<span>16 / 16</span>','<span>17 / 17</span>')
    template = template.replace(' / 16</span>',' / 17</span>')
    before,separator,after = template.partition('<section id="s16">')
    if not separator:
        raise ValueError('Expected conclusion slide after tanh comparison')
    for old in ('tanh 组满足最终跨 seed 稳定标准，支持继续推进任务难度。',
                'tanh 组出现预定可行检查点，但最终组尚未稳定通过。',
                'tanh 组没有预定检查点达到可行性门槛，放碗边界仍未突破。'):
        after = after.replace(old,message)
    return before+slide+'<section id="s17">'+after


def append_squashed_gsde_slide(template):
    """Insert the verified tanh-versus-clipped gSDE comparison before the conclusion."""
    data = load_final_evidence()
    if data is None:
        return template
    summary = data['summary']
    rows = ''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                   f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in data['comparison']['seeds'])
    result = (f'最终均值 {100*summary["mean_success_rate"]:.1f}% ± {100*summary["sample_std_success_rate"]:.1f} 个百分点；'
              f'训练成功 {sum(r["training_successes"] for r in summary["seeds"]):,}/'
              f'{sum(r["training_episodes"] for r in summary["seeds"]):,} 回合。')
    message = conclusion(summary)
    slide = '''<section id="s15"><span class="kicker">ACTION MAPPING</span>
<h2>方法 9：gSDE 硬裁剪与 tanh 对照</h2>
<div class="columns"><div class="card"><p>直接对照方法 8 的 gSDE。</p>
<p>同 CNN、奖励、KL 与百万步预算。</p><p>仅 squash_output 改为 True。</p>
<p>潜在 std 与执行动作 std 分开记录。</p><p>同时监测边界与数值饱和。</p></div>
<div><table><tr><th>Seed</th><th>硬裁剪</th><th>tanh</th></tr>''' + rows + '''</table>
<p class="caption">三个种子的固定预算最终原生验证。</p></div></div>
<p>''' + result + '''</p><p class="caption">动作映射也改变探索幅度和密度；不声称等方差或单独证明硬裁剪导致失败。</p>
<details><summary>讲稿 · 50 秒</summary>''' + message + ''' FP32 tanh 在极端输入仍可能饱和，因此工程概率检查、实际动作统计和任务成功率需分别呈现。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>15 / 16</span></footer></section>

'''
    template = template.replace('65 次研究训练 · 3,909 万训练步 · 273 段原始回放',
                                '68 次研究训练 · 4,210 万训练步 · 288 段原始回放')
    template = template.replace('<span>15 / 15</span>','<span>16 / 16</span>')
    template = template.replace(' / 15</span>',' / 16</span>')
    before,separator,after = template.partition('<section id="s15">')
    if not separator:
        raise ValueError('Expected conclusion slide after gSDE comparison')
    for old in ('gSDE 放碗达到跨 seed 稳定标准，可继续推进任务难度。',
                'gSDE 出现可行检查点，但最终放碗能力尚未稳定。',
                'gSDE 仍未跨越放碗边界，保留负结果并继续迭代。'):
        after = after.replace(old,message)
    return before+slide+'<section id="s16">'+after


def append_gsde_slide(template):
    """Append the exploration comparison after all final evidence is verified."""
    path = ROOT/'doc/results/gsde/final/audit/summary.json'
    if not path.exists():
        return template
    append_gsde_results('## 参考资料')
    data = json.loads(path.read_text())
    comparison = json.loads((path.parent.parent/'comparison/comparison.json').read_text())
    rows = ''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                   f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in comparison['seeds'])
    if data['stable_pass']:
        conclusion = 'gSDE 放碗达到跨 seed 稳定标准，可继续推进任务难度。'
    elif data['observed_feasible']:
        conclusion = 'gSDE 出现可行检查点，但最终放碗能力尚未稳定。'
    else:
        conclusion = 'gSDE 仍未跨越放碗边界，保留负结果并继续迭代。'
    result = (f'最终均值 {100*data["mean_success_rate"]:.1f}% ± {100*data["sample_std_success_rate"]:.1f} 个百分点；'
              f'训练成功 {sum(r["training_successes"] for r in data["seeds"]):,}/'
              f'{sum(r["training_episodes"] for r in data["seeds"]):,} 回合。')
    slide = '''<section id="s14"><span class="kicker">EXPLORATION</span>
<h2>方法 8：独立高斯与 gSDE 探索</h2>
<div class="columns"><div class="card"><p>回到 CNN、原 reach/place 奖励。</p>
<p>保持 KL=0.02 与百万步预算。</p><p>状态相关噪声，每 8 步刷新。</p>
<p>log_std_init=-1.4；不重复动作。</p><p>实际动作方差另行记录。</p></div>
<div><table><tr><th>Seed</th><th>高斯</th><th>gSDE</th></tr>''' + rows + '''</table>
<p class="caption">固定预算最终原生验证，全部初态 30–39。</p></div></div>
<p>''' + result + '''</p><p class="caption">完整探索方案对照；初始化尺度在有限工程样本上接近，不能声称全状态分布等方差。</p>
<details><summary>讲稿 · 50 秒</summary>''' + conclusion + ''' gSDE 的噪声权重 std 不是动作 std。图表使用当前训练观察上的解析边缘标准差；采样回放显式固定 RNG 与噪声刷新，不替代确定性验证。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>14 / 15</span></footer></section>

'''
    template = template.replace('62 次研究训练 · 3,608 万训练步 · 258 段原始回放',
                                '65 次研究训练 · 3,909 万训练步 · 273 段原始回放')
    template = template.replace('<span>14 / 14</span>','<span>15 / 15</span>')
    template = template.replace(' / 14</span>',' / 15</span>')
    before,separator,after = template.partition('<section id="s14">')
    if not separator:
        raise ValueError('Expected conclusion slide after completed SigLIP comparison')
    after = after.replace('</div><p class="caption">',f'<p>{conclusion}</p></div><p class="caption">',1)
    return before + slide + '<section id="s15">' + after


def append_siglip_slide(template):
    """Show a final visual-comparison slide only after the report's evidence gate."""
    summary_path = ROOT / 'doc/results/siglip/final/audit/summary.json'
    if not summary_path.exists():
        return template
    append_siglip_results('## 参考资料')
    data = json.loads(summary_path.read_text())
    comparison = json.loads((summary_path.parent.parent / 'comparison/comparison.json').read_text())
    rows = ''.join(
        f'<tr><td>{row["seed"]}</td><td>{row["control"]["final_success_rate"]:.0%}</td>'
        f'<td>{row["treatment"]["final_success_rate"]:.0%}</td></tr>'
        for row in comparison['seeds'])
    result = (f'最终均值 {100*data["mean_success_rate"]:.1f}% ± '
              f'{100*data["sample_std_success_rate"]:.1f} 个百分点；'
              f'训练成功 {sum(r["training_successes"] for r in data["seeds"]):,}/'
              f'{sum(r["training_episodes"] for r in data["seeds"]):,} 回合。')
    if data['stable_pass']:
        conclusion = '冻结 SigLIP 达到跨 seed 稳定标准，支持继续向下一任务推进。'
    elif data['observed_feasible']:
        conclusion = '冻结 SigLIP 出现可行检查点，但最终组尚未稳定通过。'
    else:
        conclusion = '冻结 SigLIP 未跨过放碗边界，继续依据行为证据选择方法。'
    slide = '''<section id="s13"><span class="kicker">VISUAL REPRESENTATION</span>
<h2>方法 7：冻结 SigLIP 与从零 CNN 对照</h2>
<div class="columns"><div class="card"><p>同任务、奖励、KL 与百万步预算。</p>
<p>双路 84×84 → 官方 224 预处理。</p><p>共享冻结 SigLIP，BF16 编码。</p>
<p>2×2 空间读出 → 每相机 128 维。</p><p>8 维自身状态，原 actor/critic。</p></div>
<div><table><tr><th>Seed</th><th>CNN</th><th>SigLIP</th></tr>''' + rows + '''</table>
<p class="caption">固定预算最终原生验证，全部初态 30–39。</p></div></div>
<p>''' + result + '''</p><p class="caption">整体视觉方案干预；不分离预训练、网络结构与冻结方式。原图上采样不增加信息。</p>
<details><summary>讲稿 · 50 秒</summary>''' + conclusion + ''' 主成绩不用中间峰值替代。编码器外置于 PPO checkpoint，固定 revision 和资产哈希是重载必要依赖。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>13 / 14</span></footer></section>

'''
    template = template.replace('59 次研究训练 · 3,307 万训练步 · 243 段原始回放',
                                '62 次研究训练 · 3,608 万训练步 · 258 段原始回放')
    template = template.replace('抓取/抬升新奖励仍为 0/0/0%；下一步检验 SigLIP 视觉表示。',
                                '抓取/抬升新奖励仍为 0/0/0%；' + conclusion)
    template = template.replace('<span>13 / 13</span>', '<span>14 / 14</span>')
    template = template.replace(' / 13</span>', ' / 14</span>')
    return template.replace('<section id="s13">', slide + '<section id="s14">', 1)


def formal_content():
    """Use complete matching seed tables, or display an explicit pending panel."""
    study_path = ROOT / "configs/native-5090/rebaseline/study-v2-lr-confirmatory.json"
    study = json.loads(study_path.read_text())
    results = ROOT / "doc/results/native_5090_rebaseline/course_ab/audit"
    table = results / "final_per_seed.csv"
    if not table.exists():
        pending = '<div class="pending">正式五 seed 实验正在运行<br><small>此处不使用验证预实验代替最终测试结果。</small></div>'
        return {"STATUS": "工作稿 · 正式结果待完成", "FORMAL_REWARD": pending,
                "FORMAL_SUCCESS": pending, "FORMAL_DISTANCE": pending,
                "FORMAL_SUMMARY": "十次独立训练与六张正式图表尚待完成。"}
    if (results / "study.json").read_bytes() != study_path.read_bytes():
        raise ValueError("Presentation results do not match the frozen study")
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(c["name"], seed) for c in study["configurations"] for seed in study["seeds"]}
    observed = [(r["configuration"], int(r["seed"])) for r in rows]
    if set(observed) != expected or len(observed) != len(expected):
        raise ValueError("Missing or duplicate independent training seeds")
    if any(int(r["step"]) != study["steps"] for r in rows):
        raise ValueError("Final presentation table has unequal training budgets")
    cells = []
    for config in study["configurations"]:
        values = [float(r["success_rate"]) for r in rows if r["configuration"] == config["name"]]
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("Invalid success rate")
        cells.append(f'{html.escape(config["name"])}：{statistics.mean(values):.0%} ± {100 * statistics.stdev(values):.1f} 个百分点')
    def figures(metrics):
        """Require each requested figure and reference its local export."""
        parts = []
        for name in ("A", "B"):
            for metric in metrics:
                filename = f"{name}_{metric}.png"
                if not (results / filename).is_file():
                    raise FileNotFoundError(filename)
                parts.append(f'<img src="results/native_5090_rebaseline/course_ab/audit/{filename}" alt="{name} {metric}">')
        return '<div class="figures">' + "".join(parts) + '</div>'
    return {"STATUS": "5090 复现完成 · 讲者信息待补充",
            "FORMAL_REWARD": figures(["reward"]),
            "FORMAL_SUCCESS": figures(["success_rate"]),
            "FORMAL_DISTANCE": figures(["closure_distance"]),
            "FORMAL_SUMMARY": "；".join(cells) + "（五个训练 seed 的均值 ± 样本标准差）。"}


def append_sparse_kl_slide(template):
    """Insert the final open-drawer shaping-removal comparison while preserving the fixed control."""
    from write_sparse_kl_report import load_final_evidence
    data=load_final_evidence()
    if data is None:return template
    summary=data['summary']
    rows=''.join(f'<tr><td>{r["seed"]}</td><td>{r["control"]["final_success_rate"]:.0%}</td>'
                 f'<td>{r["treatment"]["final_success_rate"]:.0%}</td></tr>' for r in data['primary']['seeds'])
    slide='''<section id="s19"><span class="kicker">REWARD ABLATION</span>
<h2>方法 13：成功之后删除塑形奖励</h2>
<div class="columns"><div class="card"><p>回到开抽屉，直接对照方法 5。</p>
<p>保留双 CNN、八维状态与 KL=0.02。</p><p>仅移除塑形：成功 1，其余 0。</p>
<p>每 seed 1,003,520 步，从零训练。</p><p>次级对照：原视觉稀疏、无 KL 组。</p></div>
<div><table><tr><th>Seed</th><th>塑形＋KL</th><th>稀疏＋KL</th></tr>'''+rows+'''</table>
<p class="caption">固定最终模型；原始验证初态 30–39。</p></div></div>
<p>'''+f'去掉塑形后的配对平均差 {data["primary"]["mean_difference_pp"]:.1f} 个百分点；训练成功 {sum(r["training_successes"] for r in summary["seeds"]):,}/{sum(r["training_episodes"] for r in summary["seeds"]):,}。'+'''</p>
<p class="caption">本任务和预算下，KL 限制不足以替代塑形；不推断所有任务必须塑形。</p>
<details><summary>讲稿 · 45 秒</summary>方法迭代也包括删除模块。这次简化没有成功，因此保留负结果，返回放碗准备示范初始化对照。教师信息和额外成本单列；尚未得到 BC 或 BC＋PPO 结果。</details>
<footer><span>Native 5090 · PPO × LIBERO</span><span>19 / 20</span></footer></section>

'''
    template=template.replace('77 次研究训练 · 5,113 万 PPO 步 · 333 段原始回放','80 次研究训练 · 5,414 万 PPO 步 · 348 段原始回放')
    template=template.replace('<span>19 / 19</span>','<span>20 / 20</span>').replace(' / 19</span>',' / 20</span>')
    before,separator,after=template.partition('<section id="s19">')
    if not separator:raise ValueError('Expected conclusion after curriculum')
    after=after.replace('</div><p class="caption">','<p>开抽屉删除塑形未通过；返回放碗准备示范初始化对照。</p></div><p class="caption">',1)
    return before+slide+'<section id="s20">'+after


def main():
    """Render an offline HTML deck with repository-local figure references."""
    template = append_grasp_pose_slide(append_siglip_resolution_slide(append_squashed_gsde_slide(append_gsde_slide(append_siglip_slide((ROOT / "doc/SLIDES.template.html").read_text())))))
    from write_bc_slide import append_bc_slide
    from write_bc_lr_slide import append_bc_lr_slide
    from write_aux_bc_slide import append_aux_bc_slide
    from write_budget_slide import append_budget_slide
    template=append_aux_bc_slide(append_bc_lr_slide(append_bc_slide(append_sparse_kl_slide(append_curriculum_slide(template)))))
    template=append_budget_slide(template)
    from write_frozen_bc_slide import append_frozen_bc_slide
    template=append_frozen_bc_slide(template)
    from write_frozen_reward_slide import append_frozen_reward_slide
    template=append_frozen_reward_slide(template)
    from write_frozen_reward_budget_slide import append_frozen_reward_budget_slide
    template=append_frozen_reward_budget_slide(template)
    content = formal_content()
    kl = json.loads((ROOT / 'doc/results/kl_drawer/final/audit/summary.json').read_text())
    if [r['seed'] for r in kl['seeds']] != [601, 602, 603] or not kl['stable_pass']:
        raise ValueError('KL presentation requires the completed matched experiment')
    content.update(KL_FINAL=' / '.join(f"{100*r['success_rate']:.0f}" for r in kl['seeds'])+'%',
                   KL_TRAINING_SUCCESSES=f"{sum(r['training_successes'] for r in kl['seeds']):,}",
                   KL_SUMMARY=f"仅加入 target_kl=0.02：最终均值 {100*kl['mean_success_rate']:.1f}%，达到跨 seed 稳定通过标准。")
    for key, value in content.items():
        template = template.replace("{{" + key + "}}", value)
    if "{{" in template:
        raise ValueError("Unfilled presentation template field")
    output = ROOT / "doc/SLIDES.html"
    output.write_text(template)
    print(output)


if __name__ == "__main__":
    main()
