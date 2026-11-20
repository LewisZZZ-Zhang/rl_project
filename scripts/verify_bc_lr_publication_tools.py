"""Check new publication tools on real engineering data and deliberate corruptions."""
import copy
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
from archive_bc_lr_results import raw_inventory,demo_inventory,check_diagnosis,validation,completed,sha,read
from compare_bc_lr import compare
from write_bc_lr_report import validate_groups,conclusion,load_final_evidence,append_bc_lr_results
from build_bc_lr_summary import draw
from rl_project.paths import ROOT


def main():
    out=ROOT/'outputs/bc_learning_rate/publication_preflight_v1';out.mkdir(exist_ok=False)
    checks=[]
    def okay(name):checks.append(dict(name=name,passed=True))
    def rejects(name,fn):
        try:fn()
        except (ValueError,FileNotFoundError):okay(name)
        else:raise AssertionError('Accepted invalid evidence: '+name)
    stage=ROOT/'outputs/bc_learning_rate/libero_preflight';summary=read(stage/'audit/summary.json');cfg=summary['config']
    triple,episodes=compare(stage,engineering=True);assert len(episodes)==30;okay('actual_three_condition_comparison_30_paired_states')
    validate_groups(triple['seeds'],cfg['seeds'],cfg['eval_state_ids'],cfg['steps']);okay('actual_shared_cost_groups')
    for key,value in [('new_supervised_updates',1),('inherited_supervised_updates',0),('ppo_transitions_per_rate',1003520),
                      ('bc_only',float('nan')),('bc_ppo_lr_3e5',1.1),('lower_lr_vs_bc_difference_pp',123.),
                      ('lower_lr_vs_original_lr_difference_pp',123.),('original_lr_vs_bc_difference_pp',123.)]:
        rows=copy.deepcopy(triple['seeds']);rows[0][key]=value
        rejects('reject_'+key,lambda rows=rows:validate_groups(rows,cfg['seeds'],cfg['eval_state_ids'],cfg['steps']))
    rejects('reject_missing_seed',lambda:validate_groups(triple['seeds'][:-1],cfg['seeds'],cfg['eval_state_ids'],cfg['steps']))
    primary={seed:validation(stage/f'runs/seed{seed}/validation.csv',cfg['steps'],cfg['eval_state_ids']) for seed in cfg['seeds']}
    videos=raw_inventory(stage,cfg,primary);assert len(videos)==9;okay('actual_nine_ppo_raw_videos_and_final_scores')
    repeat=ROOT/'outputs/bc_learning_rate/libero_preflight_checks'
    bc=repeat/'bc_deterministic_repeat0/replay';sampled=repeat/'bc_sampled_repeat0/replay'
    expected={'bc_vs_bc_ppo_state30':[bc,stage/'replay'],
              'progress_state30':[bc,stage/'rollouts/step1024_deterministic',stage/'replay'],
              'exploration_bc_state30':[bc,sampled],
              'exploration_step1024_state30':[stage/'rollouts/step1024_deterministic',stage/'rollouts/step1024_sampled']}
    demos,references=demo_inventory(stage,cfg,expected);assert len(demos)==4 and len(references)==2;okay('actual_four_engineering_demos_and_references')
    for kind in ('bc','ppo'):
        models={str(r['seed']):r['bc_initialization']['bc_model_sha256'] if kind=='bc' else r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds']}
        originals={seed:validation(stage/f'runs/seed{seed}/bc_validation.csv',0,cfg['eval_state_ids']) for seed in cfg['seeds']} if kind=='bc' else primary
        for mode in ('deterministic','sampled'):
            result=check_diagnosis(repeat/f'{kind}_{mode}_repeat0',cfg,kind,mode,models,originals)
            assert len(result['episodes'])==30;okay(f'actual_{kind}_{mode}_30_diagnostic_episodes')
    with tempfile.TemporaryDirectory(prefix='bc-lr-publication-',dir=ROOT/'.runtime') as temp:
        temp=Path(temp);fixture=temp/'stage';fixture.mkdir()
        for origin in stage.rglob('*'):
            if origin.is_file():
                target=fixture/origin.relative_to(stage);target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(origin.resolve())
        def change(relative,mutate,check):
            target=fixture/relative;source=stage/relative;data=read(source);mutate(data)
            target.unlink();target.write_text(json.dumps(data))
            try:check()
            finally:target.unlink();target.symlink_to(source.resolve())
        for label,mutation in [('model_hash',lambda d:d.update(model_sha256='0'*64)),
                               ('checkpoint_step',lambda d:d.update(checkpoint_steps=2047)),
                               ('missing_state',lambda d:d['episodes'].pop()),
                               ('frame_count',lambda d:d['episodes'][0].update(steps=1))]:
            change('replay/replay.json',mutation,lambda label=label:rejects('reject_raw_'+label,lambda:raw_inventory(fixture,cfg,primary)))
        # Demo source paths are deliberately fixed to the original known inputs, not to the fixture directory.
        change('demo/bc_vs_bc_ppo_state30.json',lambda d:d.update(frames=1),
               lambda:rejects('reject_demo_truncation',lambda:demo_inventory(fixture,cfg,expected)))
        change('demo/bc_vs_bc_ppo_state30.json',lambda d:d['sources'][0].update(model_sha256='0'*64),
               lambda:rejects('reject_demo_wrong_model',lambda:demo_inventory(fixture,cfg,expected)))
        change('demo/bc_vs_bc_ppo_state30.json',lambda d:d.update(seed=701),
               lambda:rejects('reject_demo_wrong_seed',lambda:demo_inventory(fixture,cfg,expected)))
        assert load_final_evidence(temp/'absent') is None;okay('no_results_without_archive')
    rejects('reject_active_campaign',lambda:completed(dict(phase='running',completed=[]),6))
    rejects('reject_failed_phase',lambda:completed(dict(phase='complete',completed=[dict(exit_code=0)]*5+[dict(exit_code=1)]),6))
    diagnostics={name:read(repeat/source/'summary.json') for name,source in [
        ('bc_deterministic_reference','bc_deterministic_repeat0'),('bc_sampled_reference','bc_sampled_repeat0'),
        ('diagnosis_deterministic','ppo_deterministic_repeat0'),('diagnosis_sampled','ppo_sampled_repeat0')]}
    evidence=dict(summary=summary,triple=triple,diagnostics=diagnostics)
    template='累计 **83 次研究训练、57,153,536 个 PPO 训练转移**。全部研究现有 369 段原始回放和 57 段预定并排 demo；另有一段事后选例。\n## 参考资料'
    with patch('write_bc_lr_report.load_final_evidence',return_value=None):
        assert append_bc_lr_results(template)==template;okay('unfinished_formal_group_does_not_change_report')
    with patch('write_bc_lr_report.load_final_evidence',return_value=evidence):
        text=append_bc_lr_results(template)
        assert '86 次研究训练、60,164,096' in text and '384 段原始回放和 63 段预定并排 demo' in text
        assert '零次新监督更新' in text and text.index('## 23.')<text.index('## 参考资料');okay('rendering_and_separated_cost_ledgers_fixture_only')
    assert '不足以解决' in conclusion(dict(stable_pass=False),dict(mean_lower_lr_vs_bc_difference_pp=-1))
    assert '超过 BC-only' in conclusion(dict(stable_pass=False),dict(mean_lower_lr_vs_bc_difference_pp=1))
    assert '未证明' in conclusion(dict(stable_pass=False),dict(mean_lower_lr_vs_bc_difference_pp=0))
    assert '达到预定稳定门槛' in conclusion(dict(stable_pass=True),dict(mean_lower_lr_vs_bc_difference_pp=0));okay('all_result_decision_branches')
    means=draw(evidence,out/'engineering_plot_check');assert all(math.isclose(a,b,abs_tol=1e-10) for a,b in zip(means,[100/3,40/3,20.]));okay('plot_means_from_all_actual_engineering_seeds')
    result=dict(passed=True,engineering_only=True,formal_group_not_yet_validated=True,checks=checks,
        compared_engineering_states=30,diagnostic_episodes_checked=120,raw_ppo_videos_checked=9,engineering_demos_checked=4,
        source_sha256={name:sha(ROOT/'scripts'/name) for name in ['archive_bc_lr_results.py','write_bc_lr_report.py','build_bc_lr_summary.py','verify_bc_lr_publication_tools.py']},
        note='Uses completed engineering data and temporary fault injection. Report rendering is a test fixture, not a formal outcome. No training or simulator interaction.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),output=str(out))))


if __name__=='__main__':main()
