"""Exercise the real formal gate, with isolated read-boundary negative probes."""
import argparse
import copy
import json
from pathlib import Path
import time
from unittest.mock import patch
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
import rl_project.frozen_reward_gate as gate


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    require(not a.output.exists(),'Launch-check proof already exists')
    cfg=read(gate.FORMAL);positive=gate.validate_engineering_evidence(cfg);cases=[]
    original_read=gate.read;original_sha=gate.sha
    def reject(name,call,fragment):
        try:call()
        except (ValueError,FileNotFoundError) as error:
            require(fragment in str(error),'Unexpected rejection cause for '+name+': '+str(error))
            cases.append(dict(name=name,rejected=True,reason=str(error)))
        else:raise ValueError('Gate accepted invalid case: '+name)
    with patch.object(gate,'ARCHIVE',ROOT/'outputs/frozen_reward/nonexistent_gate_fixture'):
        reject('missing_complete_archive',lambda:gate.validate_engineering_evidence(cfg),'Complete sparse engineering archive')
    def altered(path,mutate):
        def reader(p):
            value=original_read(p)
            if Path(p)==path:
                value=copy.deepcopy(value);mutate(value)
            return value
        return reader
    probes=[('missing_repeat_pair',lambda d:d.update(exact_replay_pairs=179),'Incomplete independent replay'),
        ('missing_raw_video',lambda d:d.update(raw_videos=23),'Incomplete independent replay'),
        ('missing_reward_demo',lambda d:d.update(demos=7),'Incomplete independent replay'),
        ('unmatched_supervision',lambda d:d.update(matched_pure_bc_updates=d['matched_pure_bc_updates']+1),'Matched supervision ledger'),
        ('unexpected_new_bc_fit',lambda d:d.update(new_bc_initialization_updates=1),'initialization/interaction budget')]
    for name,mutate,fragment in probes:
        with patch.object(gate,'read',altered(gate.ARCHIVE/'verification.json',mutate)):
            reject(name,lambda:gate.validate_engineering_evidence(cfg),fragment)
    proof=read(gate.ARCHIVE/'verification.json');target=ROOT/next(k for k in proof['protected_artifacts'] if k.endswith('bc_model.zip'))
    with patch.object(gate,'sha',lambda p:'0'*64 if Path(p)==target else original_sha(p)):
        reject('changed_actual_initializer',lambda:gate.validate_engineering_evidence(cfg),'Actual model or normalization changed')
    for name,mutate in [('changed_seed',lambda c:c.update(seeds=[701,702,704])),
        ('changed_budget',lambda c:c.update(steps=1003520)),
        ('changed_visual_input',lambda c:c['visual_input_contract'].update(raw_camera_shape=[3,84,84]))]:
        changed=copy.deepcopy(cfg);mutate(changed)
        reject(name,lambda changed=changed:gate.validate_engineering_evidence(changed),'Frozen reward-ablation protocol changed')
    with patch.object(gate,'read',altered(gate.TRANSITIONS/'verification.json',lambda d:d.update(physical_action_steps=0))):
        reject('missing_physical_reward_check',lambda:gate.validate_engineering_evidence(cfg),'Missing reward-transition proof')
    require(gate.validate_engineering_evidence(cfg)==positive,'Negative probes altered the real evidence')
    result=dict(passed=True,positive=positive,negative_cases=cases,gate_source_sha256=sha(Path(gate.__file__)),
        check_source_sha256=sha(Path(__file__)),verified_at=time.time(),
        isolation='Negative probes alter function reads or digest results in this process only; real source and evidence files remain unchanged.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    require(a.output.resolve()==gate.CHECKS.resolve(),'Write the formal gate proof to its configured location')
    gate.require_formal_gate(cfg)
    print(json.dumps(dict(passed=True,negative_cases=len(cases),archive_sha256=positive['archive_sha256'])))


if __name__=='__main__':main()
