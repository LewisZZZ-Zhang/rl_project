"""Verify offline comparison and isolated method15 slide rendering before results."""
import copy
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import torch
from playwright.sync_api import sync_playwright
from compare_bc_lr_drift import compare,verify_moments,sha,read
from write_bc_lr_slide import append_bc_lr_slide
from rl_project.paths import ROOT


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(exist_ok=False);checks=[]
    def okay(name):checks.append(dict(name=name,passed=True))
    def rejects(name,fn):
        try:fn()
        except ValueError:okay(name)
        else:raise AssertionError('Accepted corrupted evidence: '+name)
    source=ROOT/'outputs/bc_initialization/formal_drift_v1';original=read(source/'summary.json')
    result=compare(source,source)
    assert len(result['seeds'])==3 and all(r['initial_bc_inference_exact'] for r in result['seeds'])
    assert all(c['kl_mean_difference']==c['teacher_mse_difference']==0 for r in result['seeds'] for c in r['conditions'].values())
    okay('real_historical_moments_self_comparison_has_zero_differences')
    okay('independent_torch_kl_and_raw_demonstration_mse_all_three_seeds_four_conditions')
    for key,value in [('gradient_updates',1),('simulator_steps',1),('source_sha256','0'*64),('dataset_summary_sha256','0'*64)]:
        changed=copy.deepcopy(original);changed[key]=value
        rejects('reject_'+key,lambda changed=changed:verify_moments(source,changed))
    changed=copy.deepcopy(original);changed['seeds'][0]['saved_moments_sha256']='0'*64
    rejects('reject_changed_moments',lambda:verify_moments(source,changed))
    for key in ['kl_bc_to_candidate_mean','kl_bc_to_candidate_p95','teacher_action_mse','clipped_mean_teacher_action_mse']:
        changed=copy.deepcopy(original);changed['seeds'][0]['conditions']['final_model_final_norm']['all'][key]+=1
        rejects('reject_'+key,lambda changed=changed:verify_moments(source,changed))
    old=ROOT/'doc/SLIDES.html';before=old.read_bytes()
    assert not (ROOT/'doc/results/bc_learning_rate/final').exists(),'Preparation check must precede formal publication'
    subprocess.run(['/home/lewis/miniconda3/envs/rl-ppo-5090/bin/python','scripts/build_slides.py'],cwd=ROOT,check=True)
    assert old.read_bytes()==before;okay('conditional_integration_leaves_current_slides_byte_identical')
    template=before.decode()
    with patch('write_bc_lr_slide.load_final_evidence',return_value=None):
        assert append_bc_lr_slide(template)==template;okay('no_formal_archive_no_method15_slide')
    # Use the real completed engineering scores only in an isolated, explicitly marked test fixture.
    data=read(ROOT/'doc/results/bc_learning_rate/preparation/publication_tools_check.json')['actual_engineering_comparison']
    summary=read(ROOT/'doc/results/bc_learning_rate/libero_preflight/audit/summary.json')
    with patch('write_bc_lr_slide.load_final_evidence',return_value=dict(summary=summary,triple=data)):
        rendered=append_bc_lr_slide(template)
    assert rendered.count('<section ')==22 and rendered.count('id="s21"')==rendered.count('id="s22"')==1
    assert '新增监督更新：0' in rendered and '6,016 万' in rendered and '目前还没有新学习率的正式结果' not in rendered
    okay('isolated_engineering_fixture_numbering_cost_and_result_labels')
    fixture=out/'engineering_slide_fixture.html'
    marker='<meta charset=\"utf-8\">'
    assert marker in rendered
    fixture.write_text(rendered.replace(marker,marker+'<base href=\"'+(ROOT/'doc').as_uri()+'/\">',1))
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(headless=True)
        page=browser.new_page(viewport=dict(width=1280,height=900),device_scale_factor=1)
        errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(fixture.resolve().as_uri());page.evaluate('document.fonts.ready')
        assert page.locator('img').evaluate_all('images => images.every(i => i.complete && i.naturalWidth > 0)')
        page.locator('#mode').click();layout=[]
        for index in range(22):
            if index:page.keyboard.press('ArrowRight')
            section=page.locator(f'#s{index+1}');assert section.is_visible()
            box=section.bounding_box();overflow=section.evaluate('element => element.scrollWidth > element.clientWidth + 1')
            assert not overflow and box['height']<=850,(index,box)
            layout.append(dict(slide=index+1,height=box['height'],horizontal_overflow=overflow))
            if index==20:section.screenshot(path=str(out/'engineering_slide_fixture.png'))
        page.keyboard.press('ArrowLeft');assert page.locator('#s21').is_visible()
        page.keyboard.press('Escape');assert page.locator('section:visible').count()==22 and not errors,errors
        browser.close();okay('all_22_fixture_slides_navigation_images_and_bounds')
    record=dict(passed=True,checks=checks,formal_results_used=False,
        historical_formal_drift_only=True,independent_gaussian_conditions_checked=12,observations_per_condition=6369,
        isolated_slide_fixture_uses_engineering_scores=True,visual_human_review=False,layout=layout,
        gradient_updates=0,simulator_steps=0,
        source_sha256={name:sha(ROOT/'scripts'/name) for name in ['compare_bc_lr_drift.py','write_bc_lr_slide.py','build_slides.py','check_slides.py','verify_bc_lr_analysis_tools.py']})
    (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),output=str(out))))


if __name__=='__main__':main()
