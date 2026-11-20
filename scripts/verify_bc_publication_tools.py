"""Exercise publication validators against completed engineering evidence only."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import archive_bc_results as archive
import write_bc_report as report

ROOT = archive.ROOT


def main():
    stage = ROOT/'outputs/bc_initialization/libero_preflight'
    checks = ROOT/'outputs/bc_initialization/libero_preflight_checks'
    summary = archive.read(stage/'audit/summary.json'); cfg = summary['config']
    primary = {'bc':{},'ppo':{}}; models = {'bc':{},'ppo':{}}
    passed = []
    def reject(name, action):
        try: action()
        except (ValueError,FileNotFoundError): passed.append(name)
        else: raise AssertionError('Accepted invalid evidence: '+name)
    for row in summary['seeds']:
        seed = row['seed']; run = stage/'runs'/f'seed{seed}'
        for kind,file,steps,digest in [('bc','bc_validation.csv',0,row['bc_initialization']['bc_model_sha256']),
                                       ('ppo','validation.csv',2048,row['checkpoint_sha256']['final_model.zip'])]:
            primary[kind][seed] = archive.validation(run/file,steps,cfg['eval_state_ids'])
            models[kind][str(seed)] = digest
    for kind in ('bc','ppo'):
        for mode in ('deterministic','sampled'):
            archive.check_diagnosis(checks/f'{kind}_{mode}_repeat0',cfg,kind,mode,models[kind],primary[kind])
    passed.append('all_120_real_engineering_diagnostic_episodes')
    archive.check_zip(stage/'audit/evidence.zip'); passed.append('actual_engineering_audit_zip')
    with tempfile.TemporaryDirectory(prefix='bc-publication-',dir=ROOT/'.runtime') as temp:
        root = Path(temp)
        for kind in ('bc','ppo'):
            source = checks/f'{kind}_deterministic_repeat0'; folder = root/kind; folder.mkdir()
            for path in source.glob('*.json'): shutil.copy2(path,folder/path.name)
            path = folder/'summary.json'; original = path.read_bytes(); data = archive.read(path)
            def check(): return archive.check_diagnosis(folder,cfg,kind,'deterministic',models[kind],primary[kind])
            for label,alter in [('wrong_model',lambda d:d['model_sha256'].__setitem__('997','0'*64)),
                                ('duplicate_state',lambda d:d['episodes'].__setitem__(1,copy.deepcopy(d['episodes'][0]))),
                                ('wrong_action_rng',lambda d:d.__setitem__('action_seed_base',20261119)),
                                ('changed_source',lambda d:d.__setitem__('diagnostic_source_sha256','0'*64)),
                                ('changed_return',lambda d:d['episodes'][0].__setitem__('native_return',2.0))]:
                altered = copy.deepcopy(data); alter(altered); path.write_text(json.dumps(altered))
                reject(kind+'_'+label,check); path.write_bytes(original)
            trace_path = folder/'seed997_state30_trajectory.json'; original_trace = trace_path.read_bytes()
            trace = archive.read(trace_path); trace['trajectory'][0]['step'] = 2
            trace_path.write_text(json.dumps(trace)); reject(kind+'_missing_trace_step',check);trace_path.write_bytes(original_trace)
            changed_primary = copy.deepcopy(primary[kind]); changed_primary[997][30]['success'] = str(1-float(changed_primary[997][30]['success']))
            reject(kind+'_primary_replay_disagreement',lambda:archive.check_diagnosis(folder,cfg,kind,'deterministic',models[kind],changed_primary))
            if kind == 'bc':
                trace = archive.read(trace_path);trace['trajectory'][0]['reward'] = .5
                trace_path.write_text(json.dumps(trace));reject('shaped_reward_as_native',check);trace_path.write_bytes(original_trace)
        reject('active_job_before_any_output_read',lambda:archive.validate_stage(root/'absent',dict(phase='running')))
        reject('error_job',lambda:archive.completed(dict(phase='error',completed=[]),8))
        reject('missing_stage',lambda:archive.completed(dict(phase='complete',completed=[dict(exit_code=0)]*7),8))
        reject('failed_stage',lambda:archive.completed(dict(phase='complete',completed=[dict(exit_code=0)]*7+[dict(exit_code=1)]),8))
        require_missing = report.load_final_evidence(root/'not_created')
        assert require_missing is None
        passed.append('missing_archive_emits_no_result')
        empty = root/'empty'; empty.mkdir();reject('empty_archive',lambda:report.load_final_evidence(empty))
    assert report.append_bc_results('no formal archive yet') == 'no formal archive yet'
    passed.append('pending_formal_group_leaves_report_unchanged')
    result = dict(passed=True,checks=passed,real_engineering_diagnostic_episodes=120,
        formal_campaign_inspected=False,formal_publication_verified=False,
        limitation='Final model/video/complete formal archive validation remains pending campaign completion.',
        source_sha256={name:archive.sha(ROOT/'scripts'/name) for name in
                       ('archive_bc_results.py','write_bc_report.py','verify_bc_publication_tools.py')},
        engineering_summary_sha256=archive.sha(stage/'audit/summary.json'),checked_at=time.time())
    output = ROOT/'doc/results/bc_initialization/publication_preparation'
    output.mkdir(parents=True,exist_ok=True)
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':main()
