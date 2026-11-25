"""Gate, train, and evaluate two PPOs differing only in their reward function."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text())
def write(p,d):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def paired_receipts(root):
    a=root/'handcrafted';b=root/'vfe'
    assert read(a/'initial_policy.json')==read(b/'initial_policy.json'),'Initial policy or normalization differs'
    assert read(a/'initial_rollout.json')==read(b/'initial_rollout.json'),'First observation/action rollout differs'
    pa=read(a/'protocol.json');pb=read(b/'protocol.json')
    common=['seed','envs','horizon','detach_critic_from_shared_features','steps','n_steps','batch_size','n_epochs',
            'gamma','gae_lambda','learning_rate','target_kl','terminal','initialization','initial_model_sha256',
            'initial_norm_sha256','initial_state_ids','validation_initial_state_ids','checkpoint_selection',
            'script_sha256','environment_sha256','critic_policy_sha256','project_commit']
    assert all(pa[k]==pb[k] for k in common),'Shared configuration mismatch'
    return dict(passed=True,identical_initial_policy=read(a/'initial_policy.json'),
                identical_initial_rollout=read(a/'initial_rollout.json'),common_configuration={k:pa[k] for k in common})

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--engineering',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--reuse-engineering',action='store_true');p.add_argument('--execution-site',choices=['nyush145','shanghai-hpc'],default='nyush145');a=p.parse_args()
    assert not (a.preflight_only and a.reuse_engineering)
    host=socket.gethostname().split('.')[0]
    if a.execution_site=='nyush145':
        assert os.environ.get('CUDA_VISIBLE_DEVICES')==os.environ.get('MUJOCO_EGL_DEVICE_ID')=='7'
        assert host=='hw3242-gpu1'
    else:
        assert os.environ.get('SLURM_JOB_ID') and host.startswith(('agpu','gpu'))
        assert os.environ.get('CUDA_VISIBLE_DEVICES','').isdigit()
        assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ.get('MUJOCO_EGL_DEVICE_ID')
    assignment=dict(site=a.execution_site,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                    slurm_job_id=os.environ.get('SLURM_JOB_ID'),slurm_step_gpus=os.environ.get('SLURM_STEP_GPUS'))
    out=a.output.resolve();eng=a.engineering.resolve();out.mkdir(exist_ok=False,parents=True)
    assert read(eng/'environment_parity.json')['passed']
    status={'complete':False,'started_at':time.time(),'hostname':socket.gethostname(),'gpu_assignment':assignment,
            'project_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'objective':'PPO with handcrafted reward versus PPO with frozen VFE reward','stages':[]}
    write(out/'pipeline.json',status)
    def run(name,arguments):
        row={'name':name,'started_at':time.time(),'command':arguments}
        status['stages'].append(row);status['current_stage']=name;write(out/'pipeline.json',status)
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run([sys.executable]+arguments,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row.update(returncode=result.returncode,finished_at=time.time());write(out/'pipeline.json',status)
        if result.returncode:raise RuntimeError('Failed stage '+name)
    try:
        if not a.reuse_engineering:
            for kind in ['handcrafted','vfe']:
                run('engineering_'+kind,['scripts/run_learned_progress_pilot.py','train','--output',str(eng/kind),'--smoke','--detach-critic','--reward-kind',kind])
        proof=paired_receipts(eng)
        assert proof['common_configuration']['project_commit']==status['project_commit']
        assert proof['common_configuration']['script_sha256']==sha(ROOT/'scripts/run_learned_progress_pilot.py')
        write(eng/'paired_checks.json',proof)
        if a.preflight_only:
            status.update(complete=True,current_stage='engineering_passed',finished_at=time.time());write(out/'pipeline.json',status);return
        for kind in ['handcrafted','vfe']:
            run('train_'+kind,['scripts/run_learned_progress_pilot.py','train','--output',str(out/kind),'--detach-critic','--reward-kind',kind])
        proof=paired_receipts(out);write(out/'paired_checks.json',proof)
        for kind in ['handcrafted','vfe']:
            run('evaluate_'+kind,['scripts/run_learned_progress_pilot.py','evaluate','--output',str(out/kind)])
            run('midpoint_'+kind,['scripts/render_completion_midpoint.py','--run',str(out/kind)])
        results=[];episodes={};receipts={}
        import imageio.v2 as imageio
        for kind in ['handcrafted','vfe']:
            d=out/kind;train=read(d/'training.json');evaluation=read(d/'evaluation/summary.json')
            assert train['complete'] and train['transitions']==20480 and not train['engineering_only']
            assert evaluation['complete'] and len(evaluation['episodes'])==10
            assert [e['initial_state_id'] for e in evaluation['episodes']]==list(range(30,40))
            videos=[]
            for video in sorted(d.glob('**/*.mp4')):
                with imageio.get_reader(video) as reader:frames=sum(1 for _ in reader)
                assert frames==251,(video,frames)
                videos.append({'path':str(video.relative_to(ROOT)),'frames':frames,'sha256':sha(video)})
            assert len(videos)==13
            episodes[kind]=evaluation['episodes']
            results.append(dict(kind=kind,success_rate=evaluation['success_rate'],endpoint_success_rate=evaluation['endpoint_success_rate'],
                episodes=10,steps=20480,optimizer_steps=train['optimizer_steps'],training_seconds=train['elapsed_seconds'],videos=videos))
            for path in [d/'protocol.json',d/'training.json',d/'evaluation/summary.json',d/'initial_policy.json',d/'initial_rollout.json']:
                receipts[str(path.relative_to(ROOT))]=sha(path)
        pairs=[{'initial_state_id':x['initial_state_id'],'handcrafted_ever':x['ever_success'],'vfe_ever':y['ever_success'],
                'handcrafted_end':x['end_success'],'vfe_end':y['end_success']} for x,y in zip(episodes['handcrafted'],episodes['vfe'])]
        summary=dict(complete=True,hostname=socket.gethostname(),gpu_assignment=assignment,seed=901,groups=results,pairs=pairs,
            verification=proof,source_sha256=receipts,
            scope='Two matched short-budget PPO runs; single seed and reused ten validation states, not independent generalization testing',
            reward_scope='Whole handcrafted/native-success reward versus VFE progress difference; reward scale and endpoint convention are part of this intervention')
        write(out/'summary.json',summary)
        report=ROOT/'doc/results/reward_function_ablation';report.mkdir(exist_ok=True,parents=True)
        write(report/'results.json',summary)
        rows=['# PPO奖励函数消融：'+socket.gethostname(),'',
              '固定同一初始策略、视觉输入、PPO配置与20,480步预算，只替换训练奖励函数。',
              '', '| 奖励 | 曾经成功 | 终点成功 | 实际优化步 | 交互步数 |', '|---|---:|---:|---:|---:|']
        for g in results:
            label='我们定义的手工奖励' if g['kind']=='handcrafted' else '冻结VFE进度奖励'
            rows.append(f"| {label} | {g['success_rate']:.0%} | {g['endpoint_success_rate']:.0%} | {g['optimizer_steps']} | {g['steps']:,} |")
        rows+=['','两组初始策略、归一化、首次更新前的观察/动作采样哈希一致；相同物理轨迹的图像和状态逐位核验通过。',
               '单种子seed901、相同历史验证初态30–39，固定最终模型；仅作短预算探索，不宣称显著性或跨任务泛化。',
               '手工组为原生成功奖励＋旧势函数公式，在共同固定终止协议下运行；VFE组为终点进度差。该对照比较整套奖励，不能单独归因于进度估计质量。',
               '每组10条最终录像和固定初态30–32的3条中期录像均已解码核验，共26条，每条251帧。',
               '', '| 初态 | 手工：曾成功/终点 | VFE：曾成功/终点 |','|---|---|---|']
        for x in pairs:rows.append(f"| {x['initial_state_id']} | {int(x['handcrafted_ever'])}/{int(x['handcrafted_end'])} | {int(x['vfe_ever'])}/{int(x['vfe_end'])} |")
        (report/'RESULTS.md').write_text('\n'.join(rows)+'\n')
        status.update(complete=True,current_stage='complete',finished_at=time.time());write(out/'pipeline.json',status)
    except BaseException as e:
        status.update(error=repr(e),finished_at=time.time());write(out/'pipeline.json',status);raise

if __name__=='__main__':main()
