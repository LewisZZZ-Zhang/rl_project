"""Audit the complete frozen campaign and export report tables and fixed demo cases."""
import copy
import csv
import hashlib
import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol=load(ROOT/'configs/formal/protocol.json')
    queue=load(ROOT/'configs/formal/queue.json')
    snapshot=load(ROOT/'outputs/formal_status/summary.json')
    assert snapshot['status']=='complete' and all(r['status']=='complete' and not r['alive'] for r in snapshot['runs'])
    assert len(queue['runs'])==len(snapshot['runs'])==30
    assert queue['protocol_sha256']==sha(ROOT/'configs/formal/protocol.json')==snapshot['protocol_sha256']
    records=[];demos=[];audit_sources=[];paired={};task_configs={};asset_hashes={};versions=[];trees=set();starts=[];ends=[]
    for entry in queue['runs']:
        config=load(ROOT/entry['config']);folder=ROOT/entry['output']
        manifest=load(folder/'manifest.json');done=load(folder/'complete.json');audit=load(folder/'artifact_audit.json')
        assert sha(ROOT/entry['config'])==entry['config_sha256'] and config==manifest['config']
        assert audit['passed'] and audit['protocol_sha256']==queue['protocol_sha256']
        assert audit['checkpoint_count']==4 and audit['video_count']==audit['evaluation_episodes']==200
        assert audit['normal_conda_verified'] and audit['training_ids']==list(range(30))
        assert done['steps']==config['total_timesteps'] and done['early_stop_reason'] is None and not done['probe']
        assert manifest['trainable_parameters']==793871 and manifest['frozen_backbone_parameters']==11176512
        assert manifest['libero_commit']=='f78abd68ee283de9f9be3c8f7e2a9ad60246e95c'
        assert manifest['python_prefix']=='/home/tz2668/miniconda3/envs/rl-report'
        versions.append(manifest['versions'])
        task=config['task'];seed=config['seed'];group=config['group'];condition=f'{group}-{task}'
        paired.setdefault((task,seed),set()).add(manifest['initial_policy_sha256'])
        asset_hashes.setdefault(task,set()).add((manifest['task_bddl_sha256'],manifest['initial_states_sha256']))
        normalized=copy.deepcopy(config)
        for key in ['id','group','seed']:normalized.pop(key)
        normalized['ppo'].pop('clip_range')
        if task in task_configs:assert normalized==task_configs[task]
        task_configs[task]=normalized
        assert config['ppo']['clip_range']==protocol['groups'][group]
        trees.add(subprocess.check_output(['git','rev-parse',manifest['commit']+':src/ppo_report'],cwd=ROOT,text=True).strip())
        starts.append(manifest['start_time']);ends.append(manifest['start_time']+done['elapsed_seconds'])
        for step in config['evaluation_steps']:
            summary=load(folder/f'step{step}/evaluation/summary.json')
            assert summary['complete'] and summary['completed_episodes']==50
            assert [r['initial_state_id'] for r in summary['episodes']]==list(range(50))
            assert summary['frozen_policy_verified'] and summary['frozen_normalization_verified']
            if seed==2201:
                for sid in [0,30]:
                    ep=summary['episodes'][sid]
                    relative=f"{entry['output']}/step{step}/evaluation/{ep['video']}"
                    demos.append(dict(condition=condition,seed=seed,checkpoint=step,initial_state_id=sid,
                                      success=ep['success'],steps=ep['steps'],path=relative))
        final=load(folder/f"step{config['total_timesteps']}/evaluation/summary.json")
        successful=[e['steps'] for e in final['episodes'] if e['success']]
        records.append(dict(id=entry['id'],condition=condition,seed=seed,clip=config['ppo']['clip_range'],
                            training_steps=done['steps'],successes=final['successes'],success_rate=final['success_rate'],
                            mean_return=final['mean_return'],train_success_rate=final['groups']['train']['success_rate'],
                            heldout_success_rate=final['groups']['heldout']['success_rate'],
                            successful_episode_steps=statistics.mean(successful) if successful else None,
                            all_episode_steps=statistics.mean(e['steps'] for e in final['episodes']),
                            timeout_rate=sum(e['timeout'] for e in final['episodes'])/50,
                            training_hours=done['training_seconds']/3600,
                            evaluation_hours=(done['elapsed_seconds']-done['training_seconds'])/3600))
        audit_sources.append(dict(id=entry['id'],audit_sha256=sha(folder/'artifact_audit.json'),
                                 manifest_sha256=sha(folder/'manifest.json'),config_sha256=entry['config_sha256']))
    assert all(len(v)==1 for v in paired.values()) and len(paired)==10
    assert len(trees)==1 and all(len(v)==1 for v in asset_hashes.values())
    assert all(v==versions[0] for v in versions)
    assert sum(r['training_steps'] for r in records)==15544320
    groups=[]
    for task in protocol['tasks']:
        for group,clip in protocol['groups'].items():
            rows=[r for r in records if r['condition']==f'{group}-{task}']
            assert sorted(r['seed'] for r in rows)==protocol['seeds']
            row=dict(condition=f'{group}-{task}',clip=clip,n=5)
            for key in ['success_rate','mean_return','train_success_rate','heldout_success_rate','timeout_rate','all_episode_steps']:
                row[key+'_mean']=statistics.mean(r[key] for r in rows)
                row[key+'_sample_std']=statistics.stdev(r[key] for r in rows)
            groups.append(row)
    out=ROOT/'doc/final_report/evidence';out.mkdir(exist_ok=True)
    for name,rows in [('final_per_seed',records),('final_groups',groups),('demo_selection',demos)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    audit=dict(passed=True,runs=30,conditions=6,seeds_per_condition=5,checkpoint_evaluations=120,
               evaluation_episodes=6000,videos_verified=6000,training_steps=15544320,
               protocol_sha256=queue['protocol_sha256'],paired_initialization_verified=True,
               task_assets_identical_across_runs=True,training_source_tree=next(iter(trees)),versions=versions[0],
               start=datetime.fromtimestamp(min(starts),ZoneInfo('Asia/Shanghai')).isoformat(),
               end=datetime.fromtimestamp(max(ends),ZoneInfo('Asia/Shanghai')).isoformat(),
               elapsed_wall_hours=(max(ends)-min(starts))/3600,sources=audit_sources)
    (out/'campaign_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (ROOT/'outputs/formal_status/demo_files_to_sync.txt').write_text('\n'.join(d['path'] for d in demos)+'\n')
    report=load(ROOT/'doc/final_report/manifest.json');report['demo_entries']=demos
    docs=[('完成结果与讨论','doc/final_report/ANALYSIS.md'),('视频索引与保存位置','doc/final_report/VIDEOS.md'),('全部30项汇总审计','doc/final_report/evidence/campaign_audit.json')]
    for title,path in docs:
        if not any(d['path']==path for d in report['documents']):report['documents'].append(dict(title=title,path=path))
    (ROOT/'doc/final_report/manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines=['# 正式实验视频','',
           '完整6000个双相机视频和逐步轨迹保存在145：`/data1/tz2668/projects/RL/ppo-report-clean/outputs/formal_v1/`。没有提交视频到Git。',
           '', '本地Hub同步48段固定对照：所有6个条件统一使用seed2201、初态0（训练集合）和30（留出集合）、4个预定checkpoint。这个展示索引在实验完成后建立，按固定编号选择，不按成功与否筛选；它不能代表五seed平均成绩。',
           '', '在最终报告页面的视频区可直接播放。每个条件的早期、中期和最终行为均保留；跨clip对照使用相同seed和初态。完整统计以50初态×5seed为准。',
           '', '|条件|seed|checkpoint|初态|官方成功|动作步数|视频|','|---|---:|---:|---:|---|---:|---|']
    for d in demos:
        lines.append(f"|{d['condition']}|{d['seed']}|{d['checkpoint']}|{d['initial_state_id']}|{'是' if d['success'] else '否'}|{d['steps']}|[播放](http://localhost:8765/media/ppo-report/{d['path']})|")
    (ROOT/'doc/final_report/VIDEOS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(audit={k:v for k,v in audit.items() if k!='sources'},groups=groups),ensure_ascii=False))


if __name__=='__main__':main()
