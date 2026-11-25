"""Run a preregistered completion-reward PPO pilot and all its fixed evaluations."""
import argparse,json,os,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--bc-reference-coefficient',type=float);p.add_argument('--completion-checkpoint',type=Path,default=Path('outputs/completion_input_probes_v1/completion_input_probes.pt'));a=p.parse_args()
    output=a.output.resolve();assert not output.exists()
    state=output.with_name(output.name+'.pipeline.json')
    checkpoint=str(a.completion_checkpoint)
    prefix=['bash','scripts/with_native_gpu_rendering.sh','.runtime/envs/rl-siglip-5090/bin/python']
    stages=[('train',['scripts/run_learned_progress_pilot.py','train','--output',str(output),'--detach-critic','--completion-checkpoint',checkpoint]),
            ('evaluate',['scripts/run_learned_progress_pilot.py','evaluate','--output',str(output)]),
            ('paired_scoring',['scripts/score_completion_policy_pair.py','--policy',str(output),'--checkpoint',checkpoint,'--output',str(output/'paired_scores')]),
            ('midpoint_videos',['scripts/render_completion_midpoint.py','--run',str(output)])]
    if a.bc_reference_coefficient is not None:stages[0][1].extend(['--bc-reference-coefficient',str(a.bc_reference_coefficient)])
    status=dict(complete=False,stages=[],started_at=time.time(),output=str(output));state.write_text(json.dumps(status,indent=2)+'\n')
    for name,command in stages:
        status['current_stage']=name;state.write_text(json.dumps(status,indent=2)+'\n');started=time.time()
        result=subprocess.run(prefix+command,cwd=ROOT,env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
        status['stages'].append(dict(stage=name,returncode=result.returncode,seconds=time.time()-started))
        if result.returncode:
            status.update(failed=True,finished_at=time.time());state.write_text(json.dumps(status,indent=2)+'\n')
            raise SystemExit(result.returncode)
    status.update(complete=True,current_stage='complete',finished_at=time.time());state.write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)

if __name__=='__main__':main()
