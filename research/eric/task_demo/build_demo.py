"""Build a portable task demonstration page from its saved evidence."""
from pathlib import Path
from html import escape
import json

root = Path(__file__).resolve().parent
record = json.loads((root / 'evidence.json').read_text())
parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>任务Demo：水平推到指定距离</title>
<style>body{font:17px/1.7 system-ui,sans-serif;max-width:960px;margin:32px auto;padding:0 20px;background:#f6f5ef;color:#233329}video{display:block;width:100%;height:auto;background:#15222a;border-radius:12px}figure{margin:24px 0;padding:16px;background:white;border:1px solid #dddeda;border-radius:14px}figcaption{font-size:15px;color:#53665a;margin-top:10px}h1{line-height:1.3}a{color:#285f4a}</style>
<h1>任务Demo：把物体水平推到指定距离</h1>
<p>机器人从正常起点接近桌上的物体，推动并停住。下面展示固定场景的三段真实训练示范，正面与腕部相机同步、正常速度播放。</p>
<p>视频来源：使用物体真值的示范控制器，为SFT提供训练数据。直接动作RL的学习成绩另行评估。</p>''']
for demo in record['demonstrations']:
    goal = demo['goal_cm']
    achieved = demo['metrics']['achieved_distance_m'] * 100
    parts.append(f'<h2>把物体向前推 {goal:g} 厘米</h2><figure>'
        f'<video controls playsinline preload="metadata" poster="{escape(demo["poster"])}" src="{escape(demo["video"])}"></video>'
        f'<figcaption>真实训练示范 · 目标 {goal:g} 厘米，实际物体位移 {achieved:.2f} 厘米。'
        '左：正面相机；右：腕部相机。20Hz原速，每段约10秒。</figcaption></figure>')
parts.append('''<h2>研究方案</h2><p>冻结的视觉SFT实际执行任务前缀，在交接点切换独立的目标条件视觉RL策略，直接输出完整动作。先训练短后缀，达到成功率门槛后逐步缩短SFT前缀、延长RL后缀。策略不输入FT传感信息。</p>
<details><summary>示范来源与播放说明</summary><p>原始128像素相机帧放大展示，动作序列及播放速度保持原样。三个目标均通过原任务距离、稳定区间、横移和支撑评分。来源、评分及文件校验记录见 <a href="evidence.json">evidence.json</a>。</p></details></html>''')
(root / 'index.html').write_text('\n'.join(parts), encoding='utf-8')
