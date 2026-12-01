"""Publish audited Z/G/F/A/B/C/E/D results while retaining original ABC evidence."""
import copy,csv,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def main():
    out=ROOT/'doc/final_report/evidence/eightclip'
    audit=load(out/'campaign_audit.json');assert audit['passed'] and audit['runs']==80
    groups=list(csv.DictReader((out/'final_groups.csv').open()));seeds=list(csv.DictReader((out/'final_per_seed.csv').open()))
    figures=load(ROOT/'outputs/formal_eightclip_figures/manifest.json');assert figures['figure_count']==48
    shutil.copytree(ROOT/'outputs/formal_eightclip_figures',out/'figures',dirs_exist_ok=True)
    m=load(ROOT/'doc/final_report/manifest.json');templates={x['id']:x for x in m['experiments']}
    experiments=[]
    for row in groups:
        name=row['condition'];group,task=name.split('-');e=copy.deepcopy(templates['A-'+task]);e.update(id=name,group=group,clip_range=float(row['clip']),planned_runs=5,completed_runs=5,status='已完成',control='A-'+task if group!='A' else 'B-'+task,controls=[g+'-'+task for g in 'ZGFABCED' if g!=group])
        e['result']={'n':5,'mean_success_rate':float(row['success_rate_mean']),'sample_std_success_rate':float(row['success_rate_sample_std']),'mean_return':float(row['mean_return_mean']),'sample_std_return':float(row['mean_return_sample_std'])}
        if group in 'ZD':e['scope']='teacher_requested_extension_after_ABC'
        if group in 'EF':e['scope']='user_requested_extension_after_ZABCD'
        if group=='G':e['scope']='user_requested_extension_after_sevenclips'
        experiments.append(e)
    m.update(experiments=experiments,subtitle='两任务分别训练；Z/G/F/A/B/C/E/D clip=0.01/0.025/0.05/0.1/0.2/0.3/0.5/1.0，各5seed；80次训练和320组评测全部完成。',status='80/80完成；0项运行；全部审计通过',updated=audit['end'][:10],pending=['80项独立产物审计与跨协议一致性审计通过','48张曲线已生成；16000段视频保留在145，128段固定编号对照供Hub播放'],note='A/B对应课程两配置；C为原扩展，Z/D为教师建议、观察ABC后冻结的新补充；E/F在观察五组后由用户追加；G=0.025在观察七组后追加。两个任务×八配置×5seed；48张指标图。未更改教师要求原文。')
    titles={'return':('训练与评测回报','平均未折扣回合累计奖励'),'kl':('Approximate KL','新旧策略的近似KL散度'),'clip':('Clip fraction','概率比超出裁剪区间的样本比例')}
    m['figures']=figures['figures']
    for f in m['figures']:
        condition,kind=f['id'].rsplit('-',1);f.update(title=condition+' · '+titles[kind][0],x='累计环境交互步数',y=titles[kind][1])
    m['run_records']=load(ROOT/'outputs/formal_status/summary.json')['runs']+load(ROOT/'outputs/formal_extreme_status/summary.json')['runs']+load(ROOT/'outputs/formal_midclip_status/summary.json')['runs']+load(ROOT/'outputs/formal_lowmid_status/summary.json')['runs']
    demos=list(csv.DictReader((out/'demo_selection.csv').open()))
    for d in demos:
        for k in ['seed','checkpoint','initial_state_id','steps']:d[k]=int(d[k])
        d['success']=d['success']=='True'
    m['demo_entries']=demos
    m['execution'].update(scheduler_alive=False,scheduler_pid=None,planned_evaluations=320,planned_episodes=16000,total_planned_evaluations=320,total_planned_episodes=16000,supplementary_protocol='configs/formal_extreme/protocol.json',supplementary_queue='configs/formal_extreme/queue.json',snapshot_time=audit['end'])
    for title,path in [('八组完整结果与分析','doc/final_report/EIGHTCLIP_RESULTS.md'),('全部80项联合审计','doc/final_report/evidence/eightclip/campaign_audit.json')]:
        if not any(d['path']==path for d in m['documents']):m['documents'].insert(0,dict(title=title,path=path))
    write(ROOT/'doc/final_report/manifest.json',m)
    lines=['# 八组PPO clip完整结果','',f"完成时间：{audit['end']}。Z/D、E/F和G全部在145 GPU4–7运行，不使用4090D。原ABC证据保留。",'',
      '80次完整训练、320组固定checkpoint评测、16000回合；各条件5seed，每seed最终50个官方初态。均值±样本标准差以seed为单位，非置信区间。', '',
      '|组|clip|关抽屉成功率|开抽屉成功率|','|---|---:|---:|---:|']
    for g in 'ZGFABCED':
        vals=[next(r for r in groups if r['condition']==g+'-'+t) for t in ['close','open']]
        lines.append('|'+g+'|'+str(float(vals[0]['clip']))+'|'+'|'.join(f"{100*float(v['success_rate_mean']):.1f}% ± {100*float(v['success_rate_sample_std']):.1f}" for v in vals)+'|')
    lines+=['','## 解释','',
      '在本模型、奖励与固定预算下，两个极端clip都比A/B/C的关抽屉均值低，且seed差异更大。开抽屉中Z=0.01只有3.2%，D=1.0只有0.4%；不能把先前A/B/C的结果解释为clip越小越好。新增F=0.05开抽屉均值99.6%，高于A=0.1的91.6%，但关抽屉降至89.2%；E=0.5关抽屉97.6%，开抽屉71.6%。G=0.025关抽屉80.4%，开抽屉77.6%；开抽屉五seed为48/50/49/47/0，仍包含完全失败seed，因此不能把0.01至0.05之间描述为平滑改善或精确转折。在八个测试值中，不同任务的均值最佳clip不同；不声称显著差异或通用最优值。',
      '', '最终更新的诊断如下。Z的KL较低且超出狭窄区间的比例很高；D的KL较大而clip fraction较低，因为其区间宽。这些现象与更新过受限/过激的解释相容，但未证明失败因果。clip fraction不是零梯度比例，D=1的区间是[0,2]，仍有上界裁剪。', '',
      '|条件|最终approx KL（5seed均值）|最终clip fraction|','|---|---:|---:|']
    for r in groups:
        d=load(out/'figures'/r['condition']/'data.json');lines.append(f"|{r['condition']}|{d['curves']['approx_kl'][-1]['mean']:.5f}|{100*d['curves']['clip_fraction'][-1]['mean']:.2f}%|")
    lines+=['','## 逐seed最终成功次数（各50次）','','|条件|2201|2202|2203|2204|2205|','|---|---:|---:|---:|---:|---:|']
    for r in groups:
        rows=sorted([s for s in seeds if s['condition']==r['condition']],key=lambda x:int(x['seed']));lines.append('|'+r['condition']+'|'+'|'.join(s['successes'] for s in rows)+'|')
    lines+=['','## 一致性与边界','','训练算法、环境、视觉和资产加载核心文件逐字节一致；匹配task/seed的初始化hash一致，模型、奖励、预算、batch、epoch、评测与软件版本一致。最早四项ABC的启动脚本只开放GPU6/7，随后增加GPU4/5；联合审计单独记录这项已核实的资源差异。协议验证代码允许四个冻结协议，其配置仅clip与标识/协议元数据不同。',
      '', 'Z/D是观察ABC后按教师建议追加，E/F是观察五组后用户追加，G是观察七组后补充0.01–0.05之间的值；各自数值在对应运行前冻结。没有按最终成绩改seed、预算、checkpoint或奖励；中断的六项D迁移短运行已删除，不参与统计。跨任务奖励与训练预算不同，因此不据此比较任务方向的样本效率。',
      '', '[80项审计](evidence/eightclip/campaign_audit.json) · [逐seed表](evidence/eightclip/final_per_seed.csv) · [曲线和来源](evidence/eightclip/figures/manifest.json)']
    (ROOT/'doc/final_report/EIGHTCLIP_RESULTS.md').write_text('\n'.join(lines)+'\n')
    lines=['# 正式实验视频','', '145保留全部16000个视频和轨迹：`/data1/tz2668/projects/RL/ppo-report-clean/outputs/formal_v1/`（ABC）与`outputs/formal_extreme_v1/`（ZD），以及`outputs/formal_midclip_v1/`（EF）和`outputs/formal_lowmid_v1/`（G）。不提交视频到Git。', '', 'Hub固定展示128段：全部16个条件、seed2201、初态0和30、四个checkpoint。沿用固定编号，不按成功筛选，不能代替完整五seed统计。', '', '|条件|checkpoint|初态|成功|视频|','|---|---:|---:|---|---|']
    for d in demos:lines.append(f"|{d['condition']}|{d['checkpoint']}|{d['initial_state_id']}|{d['success']}|[播放](http://localhost:8765/media/ppo-report/{d['path']})|")
    (ROOT/'doc/final_report/VIDEOS.md').write_text('\n'.join(lines)+'\n')
    print('Published80runs,16conditions,48plots,128fixedvideoentries')
if __name__=='__main__':main()
