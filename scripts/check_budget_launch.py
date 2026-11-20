"""Exercise the completed budget gate and reject corrupted or incomplete evidence."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require
from rl_project.budget_train import validate_config
import rl_project.budget_gate as gate


def main():
    config=read(ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json');validate_config(config)
    source=ROOT/'doc/results/aux_bc_budget/libero_preflight'
    gate.require_formal_gate(config)
    rejected=[]
    with tempfile.TemporaryDirectory(prefix='budget-launch-',dir=ROOT/'.runtime') as temp:
        root=Path(temp);archive=root/'doc/results/aux_bc_budget/libero_preflight'
        shutil.copytree(source,archive)
        for name in ('src','scripts'):(root/name).symlink_to(ROOT/name,target_is_directory=True)
        proof_path=archive/'verification.json';hash_path=archive/'archive_sha256.json'
        original=proof_path.read_bytes();original_hashes=hash_path.read_bytes()
        old_root=gate.ROOT;gate.ROOT=root
        try:
            gate.require_formal_gate(config)
            for key,value in [('prefix_seeds_exact',2),('independent_prefix_evaluation_episodes',20),
                ('exact_trajectory_pairs',179),('matched_bc_controls_verified',2),
                ('probability_models_checked',8),('new_initialization_updates',1),('steps_per_seed',2048)]:
                proof=json.loads(original);proof[key]=value;proof_path.write_text(json.dumps(proof)+'\n')
                hashes=json.loads(original_hashes);hashes['verification.json']=digest(proof_path)
                hash_path.write_text(json.dumps(hashes)+'\n')
                try:gate.require_formal_gate(config)
                except ValueError:rejected.append(key)
                else:raise AssertionError('Accepted incomplete engineering evidence: '+key)
            proof_path.write_bytes(original);hash_path.write_bytes(original_hashes)
            proof_path.write_bytes(original+b' ')
            try:gate.require_formal_gate(config)
            except ValueError:rejected.append('changed_archive_bytes')
            else:raise AssertionError('Accepted changed archive bytes')
            proof_path.write_bytes(original)
            for key,value in [('steps',1003520),('seeds',[701,702])]:
                changed=copy.deepcopy(config);changed[key]=value
                try:gate.require_formal_gate(changed)
                except ValueError:rejected.append('formal_'+key)
                else:raise AssertionError('Accepted unplanned formal protocol')
            gate.require_formal_gate(config)
        finally:gate.ROOT=old_root
    result=dict(passed=True,positive_gate_passed=True,rejected_cases=rejected,source_sha256=digest(Path(__file__)),
        engineering_archive_sha256=digest(source/'archive_sha256.json'),formal_config_sha256=digest(ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json'),
        ppo_transitions_added=0,gradient_updates_added=0)
    out=ROOT/'doc/results/aux_bc_budget/preparation/formal_launch_checks.json'
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
