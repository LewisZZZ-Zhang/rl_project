"""Launch the two authorized baselines independently on physical GPU7."""
import json
from pathlib import Path
import subprocess
import time
from ppo_report.assets import ROOT


def main():
    """Require engineering checks, then start each run once with isolated outputs/logs."""
    runtime=ROOT/'.runtime'
    check=json.loads((runtime/'evaluation_check.json').read_text())
    assert check['passed'] and check['frozen_policy_verified'] and check['frozen_normalization_verified']
    probe=json.loads((ROOT/'outputs/resource512_v1/complete.json').read_text())
    assert probe['steps']==8192
    free=int(subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<12000:
        raise RuntimeError(f'GPU7 has only {free} MiB free; assess concurrency before launch')
    records=[]
    for candidate in ['pv02','pv05']:
        output=ROOT/'outputs'/f'{candidate}_seed1201_v1'
        pidfile=runtime/f'{candidate}_launch.json'
        if output.exists() or pidfile.exists():
            raise FileExistsError(f'{candidate} already has launch state; inspect, never silently restart')
        command=['bash','scripts/on_145.sh','python','-u','scripts/train.py','--config',f'configs/preliminary/{candidate}.json',
                 '--output',str(output)]
        with (runtime/f'{candidate}_seed1201_v1.log').open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record={'id':candidate,'pid':process.pid,'command':command,'output':str(output),'time':time.time()}
        pidfile.write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    print(json.dumps(records,indent=2))


if __name__=='__main__':main()
