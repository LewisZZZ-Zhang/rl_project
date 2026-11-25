"""Matched reward ablation using official LIBERO success and 50 initial states."""
import argparse,json,os,socket,subprocess,sys,time
from pathlib import Path
from run_reward_function_ablation import paired_receipts
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import sha

def write(p,d):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');temp.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--engineering',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--reuse-engineering',action='store_true');a=p.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().startswith(('agpu','gpu'))
    assert sys.prefix==sys.base_prefix and Path(sys.prefix).name=='rl-ppo-shhpc'
    assert Path(os.environ['RL_VFE_PYTHON']).parent.parent.name=='vfe-shhpc'
    assert not (a.preflight_only and a.reuse_engineering)
    out=a.output.resolve();eng=a.engineering.resolve();out.mkdir(parents=True,exist_ok=False);eng.mkdir(parents=True,exist_ok=True)
    state=dict(complete=False,started_at=time.time(),hostname=socket.gethostname(),slurm_job=os.environ['SLURM_JOB_ID'],
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),stages=[],
        objective='Handcrafted reward PPO versus frozen VFE reward PPO; official LIBERO success, 50 evaluation episodes')
    write(out/'pipeline.json',state)
    def run(name,args):
        row=dict(name=name,started_at=time.time(),command=args);state['stages'].append(row);state['current_stage']=name;write(out/'pipeline.json',state)
        with (out/(name+'.log')).open('w') as log:result=subprocess.run([sys.executable]+args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row.update(returncode=result.returncode,finished_at=time.time());write(out/'pipeline.json',state)
        if result.returncode:raise RuntimeError('Failed '+name)
    try:
        if not a.reuse_engineering:
            run('native_success_gate',['scripts/check_official_success.py','--output',str(eng/'environment_parity.json')])
            for kind in ['handcrafted','vfe']:
                run('engineering_'+kind,['scripts/run_learned_progress_pilot.py','train','--output',str(eng/kind),'--smoke','--detach-critic','--reward-kind',kind,'--official-success'])
        assert json.loads((eng/'environment_parity.json').read_text())['passed']
        proof=paired_receipts(eng)
        assert proof['common_configuration']['project_commit']==state['project_commit']
        assert proof['common_configuration']['script_sha256']==sha(ROOT/'scripts/run_learned_progress_pilot.py')
        write(eng/'paired_checks.json',proof)
        if a.preflight_only:
            state.update(complete=True,current_stage='engineering_passed',finished_at=time.time());write(out/'pipeline.json',state);return
        for kind in ['handcrafted','vfe']:
            run('train_'+kind,['scripts/run_learned_progress_pilot.py','train','--output',str(out/kind),'--detach-critic','--reward-kind',kind,'--official-success'])
        proof=paired_receipts(out);write(out/'paired_checks.json',proof)
        for kind in ['handcrafted','vfe']:
            run('evaluate50_'+kind,['scripts/evaluate_official50.py','--run',str(out/kind)])
            run('midpoint_'+kind,['scripts/evaluate_official50.py','--run',str(out/kind),'--midpoint'])
        groups=[];episodes={};receipts={}
        for kind in ['handcrafted','vfe']:
            d=out/kind;train=json.loads((d/'training.json').read_text());ev=json.loads((d/'evaluation_official50/summary.json').read_text())
            mid=json.loads((d/'midpoint_official/summary.json').read_text())
            assert train['complete'] and train['transitions']==20480 and ev['complete'] and mid['complete']
            assert [x['initial_state_id'] for x in ev['episodes']]==list(range(50))
            assert len(list(d.glob('**/*.mp4')))==53
            episodes[kind]=ev['episodes']
            groups.append(dict(kind=kind,successes=ev['successes'],episodes=50,success_rate=ev['success_rate'],
                steps=20480,optimizer_steps=train['optimizer_steps'],training_seconds=train['elapsed_seconds'],videos=53))
            for name in ['protocol.json','training.json','evaluation_official50/summary.json','midpoint_official/summary.json','initial_policy.json','initial_rollout.json']:
                receipts[str((d/name).relative_to(ROOT))]=sha(d/name)
        pairs=[dict(initial_state_id=x['initial_state_id'],handcrafted=x['success'],vfe=y['success'],handcrafted_steps=x['steps'],vfe_steps=y['steps']) for x,y in zip(episodes['handcrafted'],episodes['vfe'])]
        summary=dict(complete=True,groups=groups,pairs=pairs,verification=proof,source_sha256=receipts,seed=901,evaluation_seed=7,
            hostname=socket.gethostname(),project_commit=state['project_commit'],
            protocol='Official LIBERO native success ends episode; 10 dummy steps; 400-action cap; 50 official initial states',
            scope='Single task and training seed; benchmark initial states overlap training. Not held-out generalization or a pi0 policy comparison.',
            reward_scope='Whole handwritten/native reward versus VFE progress difference; shared native success termination in both arms')
        write(out/'summary.json',summary)
        report=ROOT/'doc/results/reward_function_ablation_official50';report.mkdir(parents=True,exist_ok=True);write(report/'results.json',summary)
        lines=['# 官方成功终止：PPO奖励消融（50次评估）','','| PPO奖励 | 官方成功率 | 训练步数 | 优化步数 |','|---|---:|---:|---:|']
        for g in groups:lines.append(f"| {g['kind']} | {g['successes']}/50（{g['success_rate']:.0%}） | {g['steps']} | {g['optimizer_steps']} |")
        lines+=['','成功即停止；10步静置，最多400个策略动作；官方初态0–49，eval seed7。',
            '相同初始策略与首次更新前轨迹哈希验证通过；冻结VFE，未重新训练。',
            '使用从包管理器全新安装的两个独立Conda环境；RL/VFE共享原有native224视觉。',
            '单任务单训练seed，官方50初态包含训练初态，不是独立留出集泛化测试。',
            '共106条视频：每组50条最终评估和3条预先指定中期录像。']
        (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        state.update(complete=True,current_stage='complete',finished_at=time.time());write(out/'pipeline.json',state)
    except BaseException as e:
        state.update(error=repr(e),finished_at=time.time());write(out/'pipeline.json',state);raise

if __name__=='__main__':main()
