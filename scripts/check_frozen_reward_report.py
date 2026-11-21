"""Exercise reward-report generation on the actual complete engineering archive."""
import argparse
import json
from pathlib import Path
from PIL import Image,ImageStat
from pypdf import PdfReader
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from write_frozen_reward_report import load_evidence,render


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    base=ROOT/'doc/results/frozen_reward/engineering_final_v1';evidence=load_evidence(base,True)
    require(evidence['proof']['new_bc_initialization_updates']==0 and len(evidence['paired_states'])==30
        and set(evidence['groups'])=={'bc','ppo','pure_bc','shaped_ppo','shaped_pure_bc'},'Wrong engineering comparison scope')
    render(evidence,a.output);verification=read(a.output/'verification.json')
    require(verification['engineering_only'] and verification['source_sha256']==sha(ROOT/'scripts/write_frozen_reward_report.py'),'Wrong generated report provenance')
    checks=[]
    for name,digest in verification['artifacts'].items():
        path=a.output/name;require(sha(path)==digest,'Generated artifact hash differs')
        if path.suffix=='.png':
            with Image.open(path) as im:
                require(min(im.size)>300 and max(ImageStat.Stat(im.convert('RGB')).stddev)>5,'Blank or undersized chart')
                checks.append(dict(file=name,dimensions=list(im.size),nonblank=True))
        if path.suffix=='.pdf':
            pdf=PdfReader(path)
            require(len(pdf.pages)==1,'Unexpected chart PDF page count')
            text=pdf.pages[0].extract_text()
            require('Seed' in text or 'success' in text,'Missing chart PDF text')
            checks.append(dict(file=name,pages=len(pdf.pages),text_checked=True))
    try:load_evidence(base,False)
    except ValueError as error:
        require('Wrong result scope' in str(error),'Unexpected formal-scope rejection')
        rejected=str(error)
    else:raise ValueError('Engineering archive accepted as formal results')
    proof=dict(passed=True,engineering_only=True,source_sha256=sha(Path(__file__)),
        report_source_sha256=sha(ROOT/'scripts/write_frozen_reward_report.py'),
        engineering_archive_sha256=evidence['archive_sha256'],parent_archive_sha256=evidence['parent_archive_sha256'],
        comparison_conditions=5,paired_initial_states=30,artifacts=checks,
        engineering_as_formal_rejected=rejected,report_verification_sha256=sha(a.output/'verification.json'),human_visual_review=False)
    (a.output/'checks.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))


if __name__=='__main__':main()
