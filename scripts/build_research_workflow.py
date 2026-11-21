"""Draw the task-progression and controlled-method-iteration research workflow."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig,ax=plt.subplots(figsize=(13,6.6));fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.99)
ax.set_xlim(0,12);ax.set_ylim(0,7.1);ax.axis('off');texts=[]
def label(x,y,text,size=13,**kw):
    """Add centered text to the workflow axes and retain the Text object for boundary checks."""
    obj=ax.text(x,y,text,ha='center',va='center',fontproperties=font,fontsize=size,**kw);texts.append(obj);return obj
def box(x,y,text,color='#e7eef5',width=2.8):
    """Draw a rounded workflow node at the given center and add its text label."""
    ax.add_patch(FancyBboxPatch((x-width/2,y-.48),width,.96,boxstyle='round,pad=.07',facecolor=color,edgecolor='#536b80',linewidth=1.2))
    label(x,y,text)
def arrow(a,b):
    """Draw a directed connection from point a to point b on the workflow axes."""
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,color='#526475',linewidth=1.5))
label(6,6.85,'任务难度 × 方法配置：先推进任务，在失败处受控迭代',17)
box(2,4.4,'选择当前任务\n与已有基线')
box(6,4.4,'固定预算训练\n原始初态评估')
box(10,4.4,'多个 seed\n稳定通过？','#e3f1e8')
arrow((3.5,4.4),(4.5,4.4));arrow((7.5,4.4),(8.5,4.4))
box(6,5.95,'更难任务；也可回头删模块、验证必要性','#e3f1e8',width=6.2)
arrow((10,4.95),(10,5.95));arrow((10,5.95),(9.25,5.95));label(10.7,5.42,'通过',11)
arrow((2.8,5.95),(2,5.95));arrow((2,5.95),(2,4.95))
box(10,1.95,'诊断失败证据\n提出可检验假设','#fff0dc')
box(6,1.95,'固定一个明确改动\n设定直接对照','#fff0dc')
box(2,1.95,'完整重训与比较\n保留成功和失败','#fff0dc')
arrow((10,3.85),(10,2.5));label(10.7,3.17,'未通过',11)
arrow((8.5,1.95),(7.5,1.95));arrow((4.5,1.95),(3.5,1.95))
arrow((2.8,2.5),(5.25,3.85));label(3.1,3.45,'同一任务再验证',11)
label(6,.85,'方法可以增加、替换或删除：输入、视觉、奖励、优化、探索、课程、示范、记忆',12)
label(6,.4,'固定最终模型与原生成功标准；全部 seed；不同预算与额外教师成本单列',11,color='#4a5966')
fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
for text in texts:
    b=text.get_window_extent(renderer)
    if not (bounds.x0<=b.x0 and bounds.x1>=b.x1 and bounds.y0<=b.y0 and bounds.y1>=b.y1):raise ValueError('Text outside figure')
out=ROOT/'doc/results/research_story';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'workflow.png',dpi=180);fig.savefig(out/'workflow.pdf');plt.close(fig)
print(out)
