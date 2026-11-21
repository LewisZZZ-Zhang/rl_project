"""Verify optional publication integration using isolated, actual engineering evidence."""
import json
import argparse
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright
from pypdf import PdfReader
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from write_frozen_reward_budget_report import load_evidence
from write_frozen_reward_budget_slide import append_frozen_reward_budget_slide
import build_research_matrix


def main():
    """Render actual engineering fixtures and verify pending formal results remain unscored."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    protected={n:sha(ROOT/n) for n in ['doc/SLIDES.html','doc/REPORT.md','doc/RESEARCH_MATRIX.md','doc/results/research_matrix/matrix.json','doc/REPORT.pdf','doc/SLIDES.pdf']}
    original=(ROOT/'doc/SLIDES.html').read_text();require(append_frozen_reward_budget_slide(original)==original,'Pending formal evidence altered slides')
    evidence=load_evidence(ROOT/'doc/results/frozen_reward_budget/engineering_final_v1',True)
    try:append_frozen_reward_budget_slide(original,evidence)
    except ValueError:pass
    else:raise ValueError('Engineering results accepted as formal slides')
    fixture=append_frozen_reward_budget_slide(original,evidence,engineering_fixture=True)
    fixture=fixture.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="'+(ROOT/'doc').as_uri()+'/">',1)
    html=output/'engineering_fixture.html';html.write_text(fixture)
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True);page=browser.new_page(viewport=dict(width=1280,height=900))
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(html.as_uri());page.evaluate('document.fonts.ready')
        require(page.locator('section').count()==27,'Wrong extended slide count')
        require(page.locator('img').evaluate_all('xs=>xs.every(x=>x.complete&&x.naturalWidth>0)'),'Missing slide image')
        page.locator('#mode').click()
        for index in range(27):
            if index:page.keyboard.press('ArrowRight')
            section=page.locator(f'#s{index+1}');require(section.is_visible(),'Slide navigation failed')
            box=section.bounding_box();overflow=section.evaluate('x=>x.scrollWidth>x.clientWidth+1')
            require(not overflow and box['height']<=850,'Slide exceeds viewport')
            if index==25:
                bottom=section.locator('p').last.bounding_box();footer=section.locator('footer').bounding_box()
                require(bottom['y']+bottom['height']<=footer['y'],'New slide overlaps footer')
                section.screenshot(path=str(output/'budget_slide.png'))
            checks.append(dict(slide=index+1,height=box['height'],horizontal_overflow=overflow))
        page.keyboard.press('ArrowLeft');require(page.locator('#s26').is_visible(),'Reverse navigation failed')
        page.keyboard.press('Escape');require(page.locator('section:visible').count()==27,'Overview navigation failed')
        page.emulate_media(media='print');page.pdf(path=str(output/'engineering_fixture.pdf'),width='13.333in',height='7.5in',print_background=True,margin={k:'0' for k in ('top','bottom','left','right')})
        browser.close()
    require(not errors,'JavaScript error in fixture')
    pdf=PdfReader(output/'engineering_fixture.pdf');require(len(pdf.pages)==27 and all(p.extract_text().strip() for p in pdf.pages),'Invalid slide PDF')
    args=sys.argv
    try:
        sys.argv=['build_research_matrix.py','--output',str(output/'matrix')];build_research_matrix.main()
    finally:sys.argv=args
    matrix=read(output/'matrix/matrix.json');require(len(matrix['cells'])==80 and sum(r['status']=='complete' for r in matrix['cells'])==24,'Changed historical matrix coverage')
    pending=next(r for r in matrix['cells'] if r['row']==19 and r['column']==3)
    require(pending['status']=='no_final_result' and 'success_rates' not in pending,'Pending matrix cell has a score')
    for name,digest in protected.items():require(sha(ROOT/name)==digest,'Layout test modified a published artifact')
    result=dict(passed=True,engineering_fixture_only=True,formal_publication_unchanged=True,formal_results_used=False,
        engineering_results_rejected_as_formal=True,missing_formal_results_leave_slides_unchanged=True,pending_matrix_has_no_score=True,
        slides=checks,matrix_cells=80,completed_matrix_cells=24,human_visual_review=False,
        source_sha256={n:sha(ROOT/'scripts'/n) for n in ['write_frozen_reward_budget_slide.py','build_slides.py','build_research_matrix.py',Path(__file__).name]},
        artifacts={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()},
        note='Only engineering layout and pending-result handling are tested; no formal outcome is inferred.')
    proof_path=ROOT/'doc/results/frozen_reward_budget/publication_tools_checks_v1.json'
    require(not proof_path.exists(),'Do not overwrite previous layout verification')
    proof_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,slides=27,matrix_cells=80,formal_publication_unchanged=True)))


if __name__=='__main__':main()
