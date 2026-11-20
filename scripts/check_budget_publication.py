"""Test budget publication layouts with actual engineering data in an isolated artifact."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
import write_budget_slide
from write_budget_report import ROOT,read,sha,verify_archive,require


def main():
    base=ROOT/'doc/results/aux_bc_budget/libero_preflight';verify_archive(base)
    evidence=dict(summary=read(base/'audit/summary.json'),comparison=read(base/'comparison/summary.json'))
    require(evidence['summary']['config']['engineering_smoke'],'Only actual engineering fixture')
    original=(ROOT/'doc/SLIDES.html').read_bytes()
    loader=write_budget_slide.load_final_evidence
    try:
        write_budget_slide.load_final_evidence=lambda:evidence
        fixture=write_budget_slide.append_budget_slide(original.decode())
    finally:write_budget_slide.load_final_evidence=loader
    fixture=fixture.replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="'+(ROOT/'doc').as_uri()+'/">',1)
    fixture=fixture.replace('SAME METHOD, DOUBLED BUDGET','ENGINEERING LAYOUT FIXTURE · 4,096 STEPS / SEED')
    fixture=fixture.replace('方法17：增加预算能否跨过边界','工程布局测试：非正式研究结果')
    output=ROOT/'.runtime/budget-report-tools-v1/slides_v2';output.mkdir(parents=True,exist_ok=False)
    path=output/'engineering_fixture.html';path.write_text(fixture)
    checks=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True);page=browser.new_page(viewport=dict(width=1280,height=900))
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path.as_uri());page.evaluate('document.fonts.ready')
        require(page.locator('section').count()==24,'Wrong extended slide count')
        require(page.locator('img').evaluate_all('xs=>xs.every(x=>x.complete&&x.naturalWidth>0)'),'Missing image')
        page.locator('#mode').click()
        for index in range(24):
            if index:page.keyboard.press('ArrowRight')
            section=page.locator(f'#s{index+1}');require(section.is_visible(),'Navigation failed')
            box=section.bounding_box();overflow=section.evaluate('x=>x.scrollWidth>x.clientWidth+1')
            require(not overflow and box['height']<=850,'Slide exceeds viewport')
            if index==22:
                content_bottom=section.locator('p').last.bounding_box()
                footer=section.locator('footer').bounding_box()
                require(content_bottom['y']+content_bottom['height']<=footer['y'],'Budget content overlaps footer')
                section.screenshot(path=str(output/'budget_slide.png'))
            checks.append(dict(slide=index+1,height=box['height'],horizontal_overflow=overflow))
        page.keyboard.press('ArrowLeft');require(page.locator('#s23').is_visible(),'Reverse navigation failed')
        page.keyboard.press('Escape');require(page.locator('section:visible').count()==24,'Overview navigation failed')
        page.emulate_media(media='print');page.pdf(path=str(output/'engineering_fixture.pdf'),width='13.333in',height='7.5in',print_background=True,margin={k:'0' for k in ('top','bottom','left','right')})
        browser.close()
    require(not errors and (ROOT/'doc/SLIDES.html').read_bytes()==original,'Fixture changed publication or produced JS errors')
    result=dict(passed=True,engineering_fixture_only=True,actual_engineering_seeds=evidence['summary']['config']['seeds'],
        formal_results_used=False,formal_publication_unchanged=True,human_visual_review=False,slides=checks,
        fixture_sha256=sha(path),source_sha256=sha(Path(__file__)),
        note='Only the new layout is exercised using actual engineering results. Budget narrative and global counters are planned formal-template placeholders, not published outcomes.')
    (ROOT/'doc/results/aux_bc_budget/preparation/slide_tools_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,slides=len(checks),budget_slide_height=checks[22]['height'],engineering_fixture_only=True)))


if __name__=='__main__':main()
