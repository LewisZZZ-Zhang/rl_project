"""Exercise the real formal gate and isolated rejection cases without changing evidence."""
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from rl_project import frozen_bc_gate as gate
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.frozen_bc_train import validate_config
from rl_project.paths import ROOT


def main():
    cfg=read(ROOT/'configs/native-5090/frozen-siglip-bc/formal.json');validate_config(cfg);gate.require_formal_gate(cfg)
    proof_path=ROOT/'doc/results/frozen_bc/libero_preflight/verification.json';proof=read(proof_path);checks=[]
    def rejected(name,call):
        try:call()
        except (ValueError,FileNotFoundError):checks.append(name)
        else:raise AssertionError('Gate accepted '+name)
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(gate,'ROOT',Path(tmp)):rejected('missing complete archive',lambda:gate.require_formal_gate(cfg))
    for name,key,value in [('missing replay pair','exact_replay_pairs',179),('missing demo','demos',5),
        ('missing raw video','raw_videos',23),('changed formal config binding','formal_config_sha256','0'*64)]:
        altered=copy.deepcopy(proof);altered[key]=value
        with patch.object(gate,'read',side_effect=lambda p:altered if Path(p)==proof_path else read(p)):
            rejected(name,lambda:gate.require_formal_gate(cfg))
    for name,mapping in [('changed model','protected_artifacts'),('changed postprocessing code','postprocessing_source_sha256')]:
        target=ROOT/next(iter(proof[mapping]))
        with patch.object(gate,'sha',side_effect=lambda p:'0'*64 if Path(p)==target else sha(p)):
            rejected(name,lambda:gate.require_formal_gate(cfg))
    altered=copy.deepcopy(cfg);altered['learning_rate']=3e-4
    rejected('changed learning protocol',lambda:gate.require_formal_gate(altered))
    altered=copy.deepcopy(cfg);altered['seeds']=[701,702]
    rejected('dropped formal seed',lambda:gate.require_formal_gate(altered))
    print(json.dumps(dict(passed=True,positive_actual_archive=True,negative_cases=checks,source_sha256=sha(Path(__file__)))))


if __name__=='__main__':main()
