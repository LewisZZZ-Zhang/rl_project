"""Validate actual M20 engineering report artifacts without simulation or learning."""
import argparse
import json
from pathlib import Path
import re
import time
import numpy as np
from PIL import Image
from pypdf import PdfReader
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from write_frozen_reward_budget_report import load_evidence


def main():
    """Check complete actual data, five-group scores, figures and engineering isolation."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    require(not a.output.exists(),'Report validation output exists')
    evidence=load_evidence(a.archive,True);proof=read(a.report/'verification.json')
    require(proof['passed'] and proof['engineering_only'] and proof['archive_sha256']==evidence['archive_sha256']
        and proof['source_sha256']==sha(ROOT/'scripts/write_frozen_reward_budget_report.py')
        and proof['parent_loader_source_sha256']==sha(ROOT/'scripts/write_frozen_reward_report.py')
        and proof['archive_schema_source_sha256']==sha(ROOT/'src/rl_project/frozen_reward_budget_gate.py'),'Report provenance changed')
    require(read(a.report/'comparison.json')==evidence,'Reported scores or costs differ from actual archive')
    require(set(proof['artifacts'])=={p.name for p in a.report.iterdir() if p.is_file()}-{'verification.json'},'Incomplete report artifacts')
    for name,digest in proof['artifacts'].items():require(sha(a.report/name)==digest,'Report artifact changed: '+name)
    require(len(evidence['paired_states'])==30 and all(len(evidence['groups'][k])==3 for k in ['bc','short_ppo','ppo','short_pure_bc','pure_bc']),
        'Missing five-group paired scores')
    figures=[]
    expected={'final_comparison':['Engineering validation only','Short PPO + BC','Long PPO + BC','Final native success'],
              'learning_curves':['Short budget','Double budget','Prefix post-update','final points post-update']}
    for name,labels in expected.items():
        png=a.report/(name+'.png');pixels=np.asarray(Image.open(png).convert('RGB'));require(float(pixels.std())>5,'Blank figure')
        pdf=a.report/(name+'.pdf');reader=PdfReader(pdf);require(len(reader.pages)==1,'Unexpected figure page count')
        text=re.sub(r'\s+',' ',' '.join(p.extract_text() or '' for p in reader.pages))
        require(all(label in text for label in labels),'Missing plot labels: '+name)
        figures.append(dict(name=name,png_sha256=sha(png),pdf_sha256=sha(pdf),pixel_std=float(pixels.std()),shape=list(pixels.shape),pages=1,labels=labels))
    try:load_evidence(a.archive,False)
    except ValueError as error:
        require('Wrong result scope' in str(error),'Unexpected formal-isolation failure');rejection=str(error)
    else:raise ValueError('Engineering scores accepted as formal')
    result=dict(passed=True,engineering_only=True,archive_sha256=evidence['archive_sha256'],report_verification_sha256=sha(a.report/'verification.json'),
        five_groups_verified=True,paired_states=30,prefix_scores=evidence['prefix_scores'],figures=figures,engineering_as_formal_rejected=rejection,
        source_sha256=sha(Path(__file__)),ppo_transitions=0,gradient_updates=0,human_visual_review=False,verified_at=time.time())
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,figures=len(figures),paired_states=30)))


if __name__=='__main__':main()
