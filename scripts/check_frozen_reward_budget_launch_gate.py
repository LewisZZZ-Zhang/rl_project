"""Exercise the real budget gate using isolated read and digest rejection probes."""
import argparse
import copy
import json
from pathlib import Path
import time
from unittest.mock import patch
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
import rl_project.frozen_reward_budget_gate as gate
import rl_project.frozen_reward_gate as parent_gate


def main():
    """Check actual complete evidence, then reject missing, changed and mismatched inputs."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    require(not a.output.exists(),'Launch-check proof already exists')
    require(a.output.resolve()==gate.CHECKS.resolve(),'Use the configured formal gate proof path')
    cfg=read(gate.FORMAL);positive=gate.validate_engineering_evidence(cfg);cases=[]
    original_read=gate.read;original_sha=gate.sha
    def reject(name,call,fragment):
        """Require the expected rejection cause without modifying any real artifact."""
        try:call()
        except (ValueError,FileNotFoundError) as error:
            require(fragment in str(error),'Unexpected rejection cause for '+name+': '+str(error))
            cases.append(dict(name=name,rejected=True,reason=str(error)))
        else:raise ValueError('Gate accepted invalid case: '+name)
    def altered(path,mutate,reader=original_read):
        """Return a copied malformed payload only at one isolated read boundary."""
        def load(p):
            """Read real evidence, replacing just the selected in-memory value."""
            value=reader(p)
            if Path(p)==path:value=copy.deepcopy(value);mutate(value)
            return value
        return load
    with patch.object(gate,'ARCHIVE',ROOT/'outputs/frozen_reward_budget/nonexistent_gate_fixture'):
        reject('missing_complete_archive',lambda:gate.validate_engineering_evidence(cfg),'Complete M20 engineering archive')
    target=gate.ARCHIVE/'ppo/seed997/validation.csv'
    with patch.object(gate,'read',altered(gate.ARCHIVE/'archive_sha256.json',lambda d:d.pop('ppo/seed997/validation.csv'))):
        reject('missing_portable_validation',lambda:gate.validate_engineering_evidence(cfg),'Required archive coverage')
    with patch.object(gate,'sha',lambda p:'0'*64 if Path(p)==target else original_sha(p)):
        reject('changed_archived_validation',lambda:gate.validate_engineering_evidence(cfg),'Changed engineering evidence')
    probes=[('missing_repeat_pair',lambda d:d.update(exact_replay_pairs=179),'Incomplete final or boundary'),
        ('missing_raw_video',lambda d:d.update(raw_videos=35),'Incomplete final or boundary'),
        ('missing_budget_demo',lambda d:d.update(demos=9),'Incomplete final or boundary'),
        ('missing_prefix_replay',lambda d:d.update(independent_prefix_replay_episodes=20),'Incomplete final or boundary'),
        ('unverified_prefix',lambda d:d.update(exact_prefix_verified=False),'Missing exact-prefix'),
        ('different_prefix_adam',lambda d:d['prefixes'][0].update(optimizer_state_exact=False),'Prefix mismatch'),
        ('unmatched_supervision',lambda d:d.update(matched_pure_bc_updates=d['matched_pure_bc_updates']+1),'Unmatched supervision'),
        ('unexpected_new_bc_fit',lambda d:d.update(new_bc_initialization_updates=1),'Incorrect engineering learning cost')]
    for name,mutate,fragment in probes:
        with patch.object(gate,'read',altered(gate.ARCHIVE/'verification.json',mutate)):
            reject(name,lambda:gate.validate_engineering_evidence(cfg),fragment)
    with patch.object(gate,'read',altered(gate.ARCHIVE/'prefix_replay_verification.json',lambda d:d['seeds'][0].update(independent_final_evaluation_rows_matched=9))):
        reject('incomplete_independent_prefix_scores',lambda:gate.validate_engineering_evidence(cfg),'Archived prefix summaries disagree')
    proof=read(gate.ARCHIVE/'verification.json');target=ROOT/next(k for k in proof['protected_artifacts'] if k.endswith('post_update_prefix/latest_model.zip'))
    with patch.object(gate,'sha',lambda p:'0'*64 if Path(p)==target else original_sha(p)):
        reject('changed_actual_boundary_model',lambda:gate.validate_engineering_evidence(cfg),'Actual model or normalization changed')
    for name,mutate in [('changed_seed',lambda c:c.update(seeds=[701,702,704])),
        ('changed_budget',lambda c:c.update(steps=2007040)),
        ('changed_visual_input',lambda c:c['visual_input_contract'].update(raw_camera_shape=[3,84,84]))]:
        changed=copy.deepcopy(cfg);mutate(changed)
        reject(name,lambda changed=changed:gate.validate_engineering_evidence(changed),'Frozen budget-extension protocol changed')
    with patch.object(parent_gate,'read',altered(parent_gate.TRANSITIONS/'verification.json',lambda d:d.update(physical_action_steps=0),parent_gate.read)):
        reject('missing_parent_physical_reward_check',lambda:gate.validate_engineering_evidence(cfg),'Missing reward-transition proof')
    require(gate.validate_engineering_evidence(cfg)==positive,'Negative probes altered actual evidence')
    result=dict(passed=True,positive=positive,negative_cases=cases,gate_source_sha256=sha(Path(gate.__file__)),
        check_source_sha256=sha(Path(__file__)),verified_at=time.time(),
        isolation='Probes change in-process reads/digests only; actual models, source, media and archives remain unchanged.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    gate.require_formal_gate(cfg)
    print(json.dumps(dict(passed=True,negative_cases=len(cases),archive_sha256=positive['archive_sha256'])))


if __name__=='__main__':main()
