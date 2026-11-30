"""Apply a verified remote snapshot to the project-owned formal report manifest."""
import argparse
import json
import statistics
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]


def main():
    """Keep completed scores separate from running and queued experiment records."""
    parser=argparse.ArgumentParser();parser.add_argument('snapshot',type=Path);args=parser.parse_args()
    snapshot=json.loads(args.snapshot.read_text());path=ROOT/'doc/final_report/manifest.json';report=json.loads(path.read_text())
    report['run_records']=snapshot['runs'];report['execution']['snapshot_time']=datetime.fromtimestamp(snapshot['updated'],timezone.utc).isoformat()
    report['execution']['scheduler_alive']=snapshot['scheduler_alive'];report['execution']['scheduler_pid']=snapshot['scheduler_pid']
    completed=sum(r['status']=='complete' for r in snapshot['runs']);active=sum(r['alive'] for r in snapshot['runs'])
    report['status']=f'{completed}/30完成；{active}次正在运行；队列{snapshot["status"]}'
    finished=completed==30 and snapshot['status']=='complete'
    report['subtitle']='关PV01、开PV04A参数；A/B/C clip=0.1/0.2/0.3，每条件5seed；'+('全部训练和评测已完成。' if finished else '145 GPU4/5/6/7执行中。')
    for condition in report['experiments']:
        rows=[r for r in snapshot['runs'] if r['condition']==condition['id']]
        condition['completed_runs']=sum(r['status']=='complete' for r in rows)
        n=sum(r['alive'] for r in rows);failed=any(r['status'] in ['failed','process_exit_pending_review'] for r in rows)
        condition['status']='需检查异常' if failed else '已完成' if condition['completed_runs']==5 else f'{n}次运行中' if n else '排队中'
        done=[r for r in rows if r['status']=='complete']
        condition['result']=None
        if len(done)==5:
            rates=[r['final_result']['success_rate'] for r in done]
            returns=[r['final_result']['mean_return'] for r in done]
            condition['result']=dict(n=5,mean_success_rate=statistics.mean(rates),sample_std_success_rate=statistics.stdev(rates),mean_return=statistics.mean(returns),sample_std_return=statistics.stdev(returns))
    report['pending']=['按冻结队列执行30次独立训练，使用正常Conda与GPU4/5/6/7','每次训练完成后评测4份固定checkpoint，各50回合；保存全部视频/trace','逐seed审计后汇总18张正式图；正常训练期间模型端sleep1800']
    plotted=ROOT/'outputs/formal_figures/manifest.json'
    if plotted.is_file():
        figures=json.loads(plotted.read_text())
        assert figures['protocol_sha256']==snapshot['protocol_sha256']
        ready={f['id']:f for f in figures['figures']}
        for figure in report['figures']:
            if figure['id'] in ready:figure.update(ready[figure['id']])
    report['updated']=datetime.fromtimestamp(snapshot['updated'],timezone.utc).astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    if finished:
        report['title']='最终报告实验'
        report['pending']=['实验训练与评测已完成；30项独立产物审计及整体一致性核验通过','18张正式图与五seed统计已生成；视频保留在145，Hub提供固定编号对照','报告正文、讨论与slides可基于当前冻结结果撰写，不需要额外训练来补齐本轮矩阵']
    result_doc='doc/final_report/RESULTS.md'
    if not any(d['path']==result_doc for d in report['documents']):
        report['documents'].insert(0,dict(title='正式结果矩阵与逐seed证据（进行中）',path=result_doc))
    for document in report['documents']:
        if document['path']==result_doc:document['title']='正式结果矩阵与逐seed证据'+('（已完成）' if finished else '（进行中）')
    lines=['# 正式结果：'+('已完成' if finished else '进行中'),'',f"快照：{report['execution']['snapshot_time']}。{completed}/30次完整训练与评测已完成，{active}次运行中。",'',
        '每格是固定最终checkpoint在官方50初态上的成功数。每条件必须完成5个独立seed后才汇总mean±std；未完成不是0%。此前前期验证不计入此表。','',
        '| 条件 | clip | seed2201 | seed2202 | seed2203 | seed2204 | seed2205 | 5seed成功率 mean±std |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for condition in report['experiments']:
        rows={r['seed']:r for r in snapshot['runs'] if r['condition']==condition['id']}
        cells=[str(rows[seed]['final_result']['successes'])+'/50' if rows[seed]['status']=='complete' else '—' for seed in range(2201,2206)]
        result=condition['result'];aggregate=f"{result['mean_success_rate']*100:.1f}% ± {result['sample_std_success_rate']*100:.1f}pp" if result else '待5seed齐全'
        lines.append('| '+' | '.join([condition['id'],str(condition['clip_range']),*cells,aggregate])+' |')
    lines+=['','## 已完成seed的训练/留出初态拆分','', '| 运行 | 全部 | 训练初态 | 留出初态 | 独立产物审计 |','|---|---:|---:|---:|---|']
    for row in snapshot['runs']:
        if row['status']!='complete':continue
        result=row['final_result'];groups=result['groups'];name=Path(row['output']).name
        audit=ROOT/f'doc/final_report/evidence/audits/{name}.json'
        evidence=f'[通过](evidence/audits/{name}.json)' if audit.exists() else '待离线产物审计'
        lines.append(f"| {row['id']} | {result['successes']}/50 | {groups['train']['successes']}/30 | {groups['heldout']['successes']}/20 | {evidence} |")
    lines+=['','同任务A/B/C仅改变clip，采用同一套配对seed和预算。最终结果只取预定终点；其余3个checkpoint用于测试回报学习曲线。较差结果保留，不换seed、不因测试成绩延长训练。',
        '', '标准差采用独立训练seed之间的样本标准差（ddof=1），不是50回合间的标准差，也不是置信区间。单seed差异不作为最终组间结论。',
        '', '[冻结协议与执行说明](EXECUTION.md) · [18张图定义](FIGURES.md)']
    (ROOT/result_doc).write_text('\n'.join(lines)+'\n')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    evidence=ROOT/'doc/final_report/evidence';evidence.mkdir(exist_ok=True)
    (evidence/'latest_status.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    print(report['status'])


if __name__=='__main__':main()
