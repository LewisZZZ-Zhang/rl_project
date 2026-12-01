"""Audit all four frozen campaigns together without changing original ABC evidence and export report tables and fixed demo cases."""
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
    protocols={name:load(ROOT/f'configs/{name}/protocol.json') for name in ['formal','formal_extreme','formal_midclip','formal_lowmid']}
    protocol=copy.deepcopy(protocols['formal']);protocol['groups']={'Z':.01,'G':.025,'F':.05,**protocol['groups'],'E':.5,'D':1.0}
    queues={name:load(ROOT/f'configs/{name}/queue.json') for name in protocols}
    hashes={name:sha(ROOT/f'configs/{name}/protocol.json') for name in protocols}
    entries=[]
    for name,expected in [('formal',30),('formal_extreme',20),('formal_midclip',20),('formal_lowmid',10)]:
        snapshot=load(ROOT/f'outputs/{name}_status/summary.json')
        assert snapshot['status']=='complete' and all(r['status']=='complete' and not r['alive'] for r in snapshot['runs'])
        assert len(queues[name]['runs'])==len(snapshot['runs'])==expected
        assert queues[name]['protocol_sha256']==hashes[name]==snapshot['protocol_sha256']
        entries.extend(queues[name]['runs'])
    assert len({e['id'] for e in entries})==80
    baseline=protocols['formal_extreme']['baseline_evidence_commit']
    core_paths=['src/ppo_report/run.py','src/ppo_report/env.py','src/ppo_report/vision.py','src/ppo_report/assets.py']
    core={p:subprocess.check_output(['git','show',f'{baseline}:{p}'],cwd=ROOT) for p in core_paths}
    wrappers={c:hashlib.sha256(subprocess.check_output(['git','show',f'{c}:scripts/on_145.sh'],cwd=ROOT)).hexdigest() for c in [baseline,'c126ee81794dc28ed49be513017cf7a05ac2dfeb']}
    verified_commits=set();wrapper_hashes=set()
    records=[];demos=[];audit_sources=[];paired={};task_configs={};asset_hashes={};versions=[];trees=set();starts=[];ends=[]
    for entry in entries:
        config=load(ROOT/entry['config']);folder=ROOT/entry['output']
        manifest=load(folder/'manifest.json');done=load(folder/'complete.json');audit=load(folder/'artifact_audit.json')
        assert sha(ROOT/entry['config'])==entry['config_sha256'] and config==manifest['config']
        assert audit['passed'] and audit['protocol_sha256']==hashes['formal_lowmid' if config['group']=='G' else 'formal_midclip' if config['group'] in ['E','F'] else 'formal_extreme' if config['group'] in ['Z','D'] else 'formal']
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
        normalized.pop('protocol_path',None)
        normalized.pop('protocol_sha256')
        if task in task_configs:assert normalized==task_configs[task]
        task_configs[task]=normalized
        assert config['ppo']['clip_range']==protocol['groups'][group]
        commit=manifest['commit']
        if commit not in verified_commits:
            for path,content in core.items():
                assert subprocess.check_output(['git','show',f'{commit}:{path}'],cwd=ROOT)==content,(commit,path)
            wrapper=hashlib.sha256(subprocess.check_output(['git','show',f'{commit}:scripts/on_145.sh'],cwd=ROOT)).hexdigest()
            assert wrapper in wrappers.values(),('Unreviewed launcher change',commit)
            wrapper_hashes.add(wrapper)
            verified_commits.add(commit)
        trees.add(subprocess.check_output(['git','rev-parse',commit+':src/ppo_report'],cwd=ROOT,text=True).strip())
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
    assert all(len(v)==1 for v in asset_hashes.values())
    assert all(v==versions[0] for v in versions)
    assert sum(r['training_steps'] for r in records)==41451520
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
    out=ROOT/'doc/final_report/evidence/eightclip';out.mkdir(parents=True,exist_ok=True)
    (out/'audits').mkdir(exist_ok=True)
    for entry in entries:
        (out/'audits'/ (Path(entry['output']).name+'.json')).write_bytes((ROOT/entry['output']/'artifact_audit.json').read_bytes())
    for name,rows in [('final_per_seed',records),('final_groups',groups),('demo_selection',demos)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    audit=dict(passed=True,runs=80,conditions=16,seeds_per_condition=5,checkpoint_evaluations=320,
               evaluation_episodes=16000,videos_verified=16000,training_steps=41451520,
               protocols_sha256=hashes,paired_initialization_verified=True,
               task_assets_identical_across_runs=True,training_source_trees=sorted(trees),training_core_files_sha256={p:hashlib.sha256(b).hexdigest() for p,b in core.items()},verified_training_commits=sorted(verified_commits),launcher_sha256=sorted(wrapper_hashes),launcher_difference="Reviewed GPU4/5 authorization added after first four ABC runs; algorithm files byte-identical",versions=versions[0],
               start=datetime.fromtimestamp(min(starts),ZoneInfo('Asia/Shanghai')).isoformat(),
               end=datetime.fromtimestamp(max(ends),ZoneInfo('Asia/Shanghai')).isoformat(),
               elapsed_wall_hours=(max(ends)-min(starts))/3600,sources=audit_sources)
    (out/'campaign_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (ROOT/'outputs/formal_lowmid_status/demo_files_to_sync.txt').write_text('\n'.join(d['path'] for d in demos if 'formal_lowmid_v1' in d['path'])+'\n')
    print(json.dumps(dict(audit={k:v for k,v in audit.items() if k!='sources'},groups=groups),ensure_ascii=False))


if __name__=='__main__':main()
