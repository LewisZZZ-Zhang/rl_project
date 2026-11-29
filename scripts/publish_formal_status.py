"""Apply a verified remote snapshot to the project-owned formal report manifest."""
import argparse
import json
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]


def main():
    """Keep completed scores separate from running and queued experiment records."""
    parser=argparse.ArgumentParser();parser.add_argument('snapshot',type=Path);args=parser.parse_args()
    snapshot=json.loads(args.snapshot.read_text());path=ROOT/'doc/final_report/manifest.json';report=json.loads(path.read_text())
    report['run_records']=snapshot['runs'];report['execution']['snapshot_time']=datetime.fromtimestamp(snapshot['updated'],timezone.utc).isoformat()
    report['execution']['scheduler_alive']=snapshot['scheduler_alive'];report['execution']['scheduler_pid']=snapshot['scheduler_pid']
    completed=sum(r['status']=='complete' for r in snapshot['runs']);active=sum(r['alive'] for r in snapshot['runs'])
    report['status']=f'{completed}/30完成；{active}次正在运行；队列{snapshot["status"]}'
    report['subtitle']='关PV01、开PV04A参数；A/B/C clip=0.1/0.2/0.3，每条件5seed；145 GPU6/7执行中。'
    for condition in report['experiments']:
        rows=[r for r in snapshot['runs'] if r['condition']==condition['id']]
        condition['completed_runs']=sum(r['status']=='complete' for r in rows)
        n=sum(r['alive'] for r in rows);failed=any(r['status'] in ['failed','process_exit_pending_review'] for r in rows)
        condition['status']='需检查异常' if failed else '已完成' if condition['completed_runs']==5 else f'{n}次运行中' if n else '排队中'
    report['pending']=['按冻结队列执行30次独立训练，使用正常Conda与GPU6/7','每次训练完成后评测4份固定checkpoint，各50回合；保存全部视频/trace','逐seed审计后汇总18张正式图；正常训练期间模型端sleep1800']
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    evidence=ROOT/'doc/final_report/evidence';evidence.mkdir(exist_ok=True)
    (evidence/'latest_status.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    print(report['status'])


if __name__=='__main__':main()
