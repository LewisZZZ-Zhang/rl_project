"""Freeze curriculum configs after the native reset/accounting checks pass."""
import argparse
import json
from pathlib import Path
from rl_project.curriculum_train import derive_config,digest
from rl_project.paths import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    checked=json.loads((ROOT/'outputs/curriculum/environment_preflight/verification.json').read_text())
    if (not checked['passed'] or checked['physics_cases']!=300 or not checked['all_pixels_physics_repeats_exact']
            or not checked['original_reset_equal'] or not checked['teacher_matches_frozen_script']):
        raise ValueError('Require complete native curriculum reset and reward checks')
    for name,expected in checked['source_sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Checked environment source changed')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,smoke in [('formal',False),('smoke',True)]:
        cfg=derive_config(ROOT/'configs/native-5090/grasp-pose/formal.json',ROOT/'outputs/grasp_pose/formal/runs',smoke)
        (args.output/f'{name}.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':main()
