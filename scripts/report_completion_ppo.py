"""Report all fixed completion-PPO outcomes, including videos and paired score failures."""
import json,shutil
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rl_project.frozen_bc_inputs import sha

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'outputs/learned_completion_ppo_seed901_v1';out=ROOT/'doc/results/learned_completion_ppo_seed901_v1'
    training=json.loads((source/'training.json').read_text());evaluation=json.loads((source/'evaluation/summary.json').read_text())
    scores=json.loads((source/'paired_scores/summary.json').read_text());mid=json.loads((source/'midpoint_visualization/summary.json').read_text())
    pipeline=json.loads(source.with_name(source.name+'.pipeline.json').read_text())
    assert all(s['complete'] for s in [training,evaluation,scores,mid,pipeline])
    assert training['transitions']==20480 and sha(source/'final_model.zip')==training['final_model_sha256']
    for src,dst in [('training.json','training.json'),('protocol.json','protocol.json'),('inference_preflight.json','inference_preflight.json'),
                    ('episode_rewards.json','episode_rewards.json'),('evaluation/summary.json','evaluation.json'),
                    ('paired_scores/summary.json','paired_scores.json'),('paired_scores/protocol.json','paired_scoring_protocol.json'),
                    ('midpoint_visualization/summary.json','midpoint_visualization.json')]:shutil.copyfile(source/src,out/dst)
    shutil.copyfile(source.with_name(source.name+'.pipeline.json'),out/'pipeline.json')
    videos=[]
    for stage,folder in [('final','evaluation'),('midpoint_preupdate','midpoint_visualization')]:
        for path in sorted((source/folder).glob('*.mp4')):
            reader=imageio.get_reader(path);frames=sum(1 for _ in reader);reader.close();assert frames==251
            videos.append(dict(stage=stage,path=path.relative_to(ROOT).as_posix(),frames=frames,sha256=sha(path)))
    assert len(videos)==13
    (out/'videos.json').write_text(json.dumps(dict(complete=True,videos=videos),indent=2)+'\n')
    old={r['initial_state_id']:r for r in scores['episodes'] if r['policy']=='official_bc'}
    new={r['initial_state_id']:r for r in scores['episodes'] if r['policy']=='completion_ppo'}
    gained=[sid for sid in old if not old[sid]['end_success'] and new[sid]['end_success']]
    lost=[sid for sid in old if old[sid]['end_success'] and not new[sid]['end_success']]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    ids=list(range(30,40));x=np.arange(10)
    axes[0].bar(x-.18,[old[s]['final_score'] for s in ids],.36,label='Official BC',color='#426783')
    axes[0].bar(x+.18,[new[s]['final_score'] for s in ids],.36,label='Completion PPO',color='#bf6c44')
    axes[0].set_xticks(x,ids);axes[0].set_xlabel('Historical validation initial state');axes[0].set_ylabel('Frozen completion score at endpoint');axes[0].set_ylim(0,1.08);axes[0].legend()
    truth=np.array([[int(old[s]['end_success']) for s in ids],[int(new[s]['end_success']) for s in ids]])
    axes[1].imshow(truth,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto');axes[1].set_xticks(x,ids);axes[1].set_yticks([0,1],['Official BC','Completion PPO']);axes[1].set_title('Native endpoint success (evaluation only)')
    for i in range(2):
        for j in range(10):axes[1].text(j,i,str(truth[i,j]),ha='center',va='center',color='black')
    fig.suptitle('Fixed final policy: 20,480 interactions, seed901; no checkpoint selection')
    fig.tight_layout();fig.savefig(out/'completion_policy_comparison.png',dpi=160);plt.close(fig)
    lines=['# PPO学习完成度奖励：首轮诊断结果','',
        '**20,480步训练及全部固定评估已完成。最终成功率40%，低于官方BC70%；不支持RL优势。**','',
        '| 条件 | 曾成功 | 终点成功 | 平均终点C分数 | 实际PPO更新 |',
        '|---|---:|---:|---:|---:|',
        '| 官方示范BC | 70% | 70% | 0.7341 | 0 |',
        '| 完成度奖励PPO（隔离critic梯度） | 40% | 40% | 0.5760 | 78 |','',
        '上述C分数来自同一冻结完成度头；它与旧VFE时间进度p不是同一量，不能跨头比较数值。相同critic隔离的旧进度PPO终点成功率60%，本轮40%。','',
        f'逐初态变化：新增成功{gained}；丢失原BC成功{lost}。',
        '平均C分数与真实成功率都下降，因此不能把本次整体退化叫作策略提高代理奖励却失败。局部评分错误仍存在：失败初态32终点C=0.9834，高于部分成功轨迹。', '',
        '训练完成80个完整250步回合。按连续20回合统计的signed-return均值约0.834、0.757、0.751、0.645；每段初态与动作不同，这个下降仅作诊断线索，不是固定分布上的因果结论。', '',
        '配置保持官方BC初始化、seed901、4env、n_steps256、batch256、n_epochs10、lr3e-5、gamma1、GAE0.95、targetKL0.02、固定BC RMS及critic梯度隔离。仅将奖励换为C(next)-C(current)。实际78次更新，旧进度隔离版108次；同交互预算不等于相同梯度预算。', '',
        'C来自在106条明确视觉弱标签上训练的固定RL视觉+state线性头，不是原RECAP/Gemma输出，也不是校准成功概率。没有使用0.5分类阈值作为奖励。模型未使用原生成功或几何训练标签。', '',
        '奖励总和与C(T)-C(0)最大误差4.09e-8；离线/在线180样本评分差最大5.96e-8。奖励头与状态归一化保持冻结，原生判据仅在独立评估中读取。最终模型SHA256 '+training['final_model_sha256']+'。', '',
        f"训练核心耗时{training['elapsed_seconds']:.1f}秒；完整训练、评估、BC配对评分和中期视频pipeline耗时{pipeline['finished_at']-pipeline['started_at']:.1f}秒。", '',
        '## 视频与配对证据', '',
        '最终10条视频和10240步pre-update的3条中期视频均已逐帧解码确认251帧，SHA256见videos.json。视频、模型、原始轨迹保存在outputs，不入Git。',
        '中期初态30、31、32在训练前指定；其终点成功分别为否、是、是，最终分别为是、否、否。中期只有3条且不用于选模，不能把它当作10条完整验证或替换固定最终结果。',
        'BC和最终PPO的全部20条轨迹共5020帧精确重放，机器人状态、模拟器状态与原生成功一致；没有只选成功视频。', '',
        '## 结论与下一诊断', '',
        '这是单种子、10个已用于探索的策略验证初态，没有统计显著性或跨任务泛化证明。训练也没有超过BC，暂无必要据此宣称额外RL计算更有效。',
        '下一步先在同一训练侧初态和随机动作种子下配对比较冻结BC与本轮最终策略的C分数，区分训练目标退化与验证泛化。若采集新策略轨迹用于后续奖励数据扩展，先冻结视觉弱标签再打开评分/原生审计，不按成功筛选轨迹。',
        '随后再决定是加入通用行为保持约束/改进critic优化，还是补充策略访问到的完成度负例；不直接延长当前PPO预算，也不把所有问题归因于稀疏奖励。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # Overall policy comparison: keep different proxy outputs in separate panels.
    overall=ROOT/'doc/results/official_bc_ppo_progress_comparison_v1'
    labels=['Official BC','BC +73','Progress PPO','Detached progress PPO','Completion PPO']
    fig,axes=plt.subplots(1,3,figsize=(15,4.9),gridspec_kw={'width_ratios':[1.6,1,1]})
    x=np.arange(5);axes[0].bar(x-.18,[.7,.7,.6,.6,.4],.36,label='Ever success',color='#84a6be');axes[0].bar(x+.18,[.7,.7,.4,.6,.4],.36,label='Endpoint success',color='#315c78')
    axes[0].set_xticks(x,labels,rotation=30,ha='right');axes[0].set_title('Native success, same10 initial states');axes[0].legend();axes[0].set_ylim(0,1)
    axes[1].bar([0,1,2],[.6516212642,.6412802041,.6829542518],color=['#426783','#a87950','#698c58']);axes[1].set_xticks([0,1,2],['BC','Progress PPO','Detached PPO'],rotation=30,ha='right');axes[1].set_title('Original frozen VFE p');axes[1].set_ylim(0,1)
    axes[2].bar([0,1],[scores['means']['official_bc']['final_score'],scores['means']['completion_ppo']['final_score']],color=['#426783','#bf6c44']);axes[2].set_xticks([0,1],['BC','Completion PPO'],rotation=30,ha='right');axes[2].set_title('New completion score C');axes[2].set_ylim(0,1)
    fig.suptitle('Exploratory single-seed study; p and C are different frozen models')
    fig.tight_layout();fig.savefig(overall/'comparison.png',dpi=160);plt.close(fig)
    report=overall/'REPORT.md';text=report.read_text();marker='## 学习完成度奖励的后续诊断'
    text=text.split(marker,1)[0].rstrip()
    report.write_text(text+'\n'+marker+'\n\n新主候选的同预算PPO已完成：20,480步、78次实际更新，曾成功/终点成功均40%；官方BC均70%。同一C评分头下平均终点分数从BC0.7341降至PPO0.5760，整体代理分数也退化，不能简单解释为提高奖励却失败。原时间进度p与新完成度C不可直接比较。\n\n最终10条及预指定中期3条视频已保存并验证。单种子、历史10初态验证；本轮未体现RL优势。详细证据见[完成度PPO报告](../learned_completion_ppo_seed901_v1/REPORT.md)。\n')
    print(json.dumps(dict(complete=True,videos_verified=len(videos),endpoint_success=evaluation['endpoint_success_rate'],gained=gained,lost=lost)))

if __name__=='__main__':main()
