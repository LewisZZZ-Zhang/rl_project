"""Merge one G snapshot without discarding the completed seven-group record."""
import argparse,json,statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);a=p.parse_args();s=json.loads(a.snapshot.read_text())
 mpath=ROOT/'doc/final_report/manifest.json';m=json.loads(mpath.read_text());assert len(s['runs'])==10 and set(s['groups'])=={'G'}
 m['run_records']=[x for x in m['run_records'] if not x['id'].startswith(('G-',))]+s['runs']
 completed=sum(x['status']=='complete' for x in s['runs']);active=sum(x['alive'] for x in s['runs'])
 m['status']=f'原70项完成；G {completed}/10完成、{active}项运行中'
 m['execution'].update(snapshot_time=datetime.fromtimestamp(s['updated'],ZoneInfo('Asia/Shanghai')).isoformat(),scheduler_alive=s['scheduler_alive'],scheduler_pid=s['scheduler_pid'],additional_protocol='configs/formal_lowmid/protocol.json',total_planned_evaluations=320,total_planned_episodes=16000)
 m['updated']=datetime.fromtimestamp(s['updated'],ZoneInfo('Asia/Shanghai')).date().isoformat()
 for e in m['experiments']:
  if e['group'] not in ['G']:continue
  rows=[x for x in s['runs'] if x['condition']==e['id']];n=sum(x['status']=='complete' for x in rows);live=sum(x['alive'] for x in rows)
  e.update(completed_runs=n,status='已完成待汇总审计' if n==5 else f'{live}项运行中' if live else '排队中')
  done=[x for x in rows if x['status']=='complete' and (ROOT/x['output']/'artifact_audit.json').exists()]
  if len(done)==5:
   rates=[x['final_result']['success_rate'] for x in done];returns=[x['final_result']['mean_return'] for x in done]
   e['result']=dict(n=5,mean_success_rate=statistics.mean(rates),sample_std_success_rate=statistics.stdev(rates),mean_return=statistics.mean(returns),sample_std_return=statistics.stdev(returns))
 mpath.write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');print(m['status'])
if __name__=='__main__':main()
