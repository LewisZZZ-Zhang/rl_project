"""Require complete actual M20 engineering evidence before any formal long run."""
import json
from pathlib import Path
import zipfile
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.frozen_reward_gate import require_formal_gate as require_parent_gate

ARCHIVE=ROOT/'doc/results/frozen_reward_budget/engineering_final_v1'
CHECKS=ROOT/'doc/results/frozen_reward_budget/launch_gate_checks_v1.json'
FORMAL=ROOT/'configs/native-5090/frozen-siglip-reward-budget/formal.json'


def required_archive_files(seeds):
    """List the portable evidence required for every run, control and budget boundary."""
    required={n+'.json' for n in ['training_audit','continued_audit','training_status','postprocessing_status',
        'prefix_replay_verification','replay_verification','progress_verification','demo_index','video_inventory','diagnostics','verification']}
    required.update(['trajectories.zip','source_inventory.zip'])
    common=['manifest.json','validation.csv','bc_validation.csv','bc_initialization.json','auxiliary_batches.jsonl','complete.json']
    for seed in seeds:
        required.add(f'replays_seed{seed}.json')
        for label in ['ppo','pure_bc']:
            names=common+(['auxiliary_accounting.json','optimizer_steps.json','encoder_checks.json','initialization_reuse.json','bc_revalidation.csv',
                           *[f'train_{i}.monitor.csv' for i in range(4)]] if label=='ppo' else ['continuation_accounting.json'])
            required.update(f'{label}/seed{seed}/{n}' for n in names)
        names=['capture.json','manifest.json','validation.csv','auxiliary_batches.jsonl','independent_validation.csv',*[f'train_{i}.monitor.csv' for i in range(4)]]
        required.update(f'prefix/seed{seed}/{n}' for n in names)
    return required


def validate_engineering_evidence(config):
    """Validate the complete archived and live engineering artifacts and parent lineage."""
    validate_config(config)
    require(not config['engineering_smoke'] and config['reward_mode']=='sparse'
        and config['seeds']==[701,702,703] and config['steps']==4014080
        and config['budget_extension']['prefix_steps']==2007040,'Wrong formal budget protocol')
    require(ARCHIVE.is_dir(),'Complete M20 engineering archive is required')
    index=read(ARCHIVE/'archive_sha256.json')
    require(set(index)==required_archive_files([997,998,999])
        and set(index)=={str(p.relative_to(ARCHIVE)) for p in ARCHIVE.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Required archive coverage differs')
    for name,digest in index.items():require(sha(ARCHIVE/name)==digest,'Changed engineering evidence: '+name)
    proof=read(ARCHIVE/'verification.json');smoke=proof['config'];validate_config(smoke)
    require(proof['passed'] and proof['engineering_only'] and smoke['engineering_smoke']
        and smoke['seeds']==[997,998,999] and smoke['steps']==4096
        and smoke['budget_extension']['prefix_steps']==2048,'Wrong engineering budget protocol')
    allowed={'engineering_smoke','phase','seeds','steps','eval_every','retained_steps','parent_config','parent_config_sha256','bc_reuse','budget_extension'}
    require({k:v for k,v in smoke.items() if k not in allowed}=={k:v for k,v in config.items() if k not in allowed},'Engineering and formal learning settings differ')
    dynamic={'prefix_runs','parent_archive','parent_archive_sha256','parent_audit_sha256','parent_checkpoint_sha256','prefix_steps','parent_config','parent_config_sha256'}
    require({k:v for k,v in smoke['budget_extension'].items() if k not in dynamic}=={k:v for k,v in config['budget_extension'].items() if k not in dynamic},'Budget-capture protocol differs')
    require(proof['formal_config_sha256']==sha(FORMAL) and proof['training_source_sha256']==config['source_sha256'],'Formal configuration or training source changed')
    require(proof['ppo_transitions']==12288 and proof['repeated_prefix_transitions']==6144 and proof['prefix_steps']==2048
        and proof['new_bc_initialization_updates']==0 and proof['inherited_bc_initialization_updates']==30000,'Incorrect engineering learning cost')
    require(proof['source_parent_archive_sha256']==smoke['budget_extension']['parent_archive_sha256']
        and proof['source_initialization_archive_sha256']==smoke['bc_reuse']['source_archive_sha256'],'Wrong parent or initializer lineage')
    require(proof['independent_replay_episodes']==360 and proof['exact_replay_pairs']==180 and proof['probability_checked_models']==9
        and proof['independent_prefix_replay_episodes']==30 and proof['videos_verified'] and proof['raw_videos']==36
        and proof['demos']==10 and proof['preprocessing_and_action_parity_verified'],'Incomplete final or boundary replay/media evidence')
    require([r['seed'] for r in proof['seeds']]==[997,998,999]
        and all(r['ppo_steps']==4096 and r['bc_initialization_updates']==0 and r['matched_pure_bc_verified']
            and r['encoder_frozen'] and r['auxiliary_sampling_verified']
            and r['matched_bc_optimizer_steps']==r['auxiliary_optimizer_steps']>0 for r in proof['seeds']), 'Incomplete actual learner or control audit')
    require(proof['matched_pure_bc_updates']==proof['auxiliary_batches']==sum(r['auxiliary_optimizer_steps'] for r in proof['seeds']),'Unmatched supervision ledger')
    require(proof['exact_prefix_verified'] and [r['seed'] for r in proof['prefixes']]==[997,998,999],'Missing exact-prefix evidence')
    prefix=read(ARCHIVE/'prefix_replay_verification.json')
    require(prefix['passed'] and prefix['engineering_only'] and prefix['ppo_transitions_added']==prefix['gradient_updates_added']==0
        and prefix['source_sha256']==sha(ROOT/'scripts/verify_frozen_reward_budget_prefix.py')
        and prefix['stage_summary_sha256']==sha(ARCHIVE/'training_audit.json')
        and proof['prefix_replay_verification_sha256']==sha(ARCHIVE/'prefix_replay_verification.json'),'Prefix replay provenance differs')
    require([r['seed'] for r in prefix['seeds']]==[997,998,999],'Missing independent prefix seed')
    required=['verified','policy_parameters_exact','optimizer_state_exact','observation_and_return_normalization_exact',
        'last_learner_observation_exact','auxiliary_batch_log_exact']
    for row in proof['prefixes']:
        require(all(row[k] for k in required) and row['prefix_steps']==2048 and row['maximum_parameter_difference']==0
            and row['independent_final_evaluation_rows_matched']==10,'Prefix mismatch')
        seed=row['seed'];replayed=next(r for r in prefix['seeds'] if r['seed']==seed)
        require(all(replayed[k]==v for k,v in row.items()),'Archived prefix summaries disagree')
        require(row['prefix_capture_sha256']==sha(ARCHIVE/f'prefix/seed{seed}/capture.json')
            and row['validation_sha256']==sha(ARCHIVE/f'prefix/seed{seed}/independent_validation.csv'),'Prefix payload changed')
    require(proof['independent_prefix_physical_actions']==prefix['independent_validation_actions']
        ==sum(r['validation_environment_actions'] for r in proof['prefixes']),'Incorrect independent prefix action cost')
    for name,digest in proof['postprocessing_source_sha256'].items():require(sha(ROOT/name)==digest,'Postprocessing source changed: '+name)
    for name,digest in proof['protected_artifacts'].items():require(sha(ROOT/name)==digest,'Actual model or normalization changed: '+name)
    with zipfile.ZipFile(ARCHIVE/'source_inventory.zip') as z:
        require(z.namelist()==['manifest.json'],'Unexpected source inventory')
        inventory=json.loads(z.read('manifest.json'))
    require(len(inventory)==proof['files'] and sum(v['bytes'] for v in inventory.values())==proof['bytes'],'Source inventory coverage differs')
    for name,record in inventory.items():
        path=ROOT/name
        require(path.is_file() and path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],'Actual engineering artifact changed: '+name)
    require(len(proof['historical_video_references'])==2,'Missing short/long comparison provenance')
    for row in proof['historical_video_references']:
        require(sha(ROOT/row['video'])==row['video_sha256'] and sha(ROOT/row['trace'])==row['trace_sha256'],'Historical short-budget comparison changed')
    parent=require_parent_gate(read(ROOT/'configs/native-5090/frozen-siglip-reward/formal.json'))
    return dict(passed=True,archive_sha256=sha(ARCHIVE/'archive_sha256.json'),formal_config_sha256=sha(FORMAL),
        gate_source_sha256=sha(Path(__file__)),parent_reward_gate=parent,actual_inventory_files=len(inventory),
        actual_protected_artifacts=len(proof['protected_artifacts']),required_portable_files=len(index))


def require_formal_gate(config):
    """Require both real positive evidence and successful isolated rejection probes."""
    evidence=validate_engineering_evidence(config);checks=read(CHECKS)
    require(checks['passed'] and checks['positive']==evidence and checks['gate_source_sha256']==sha(Path(__file__))
        and checks['check_source_sha256']==sha(ROOT/'scripts/check_frozen_reward_budget_launch_gate.py')
        and len(checks['negative_cases'])>=10 and all(r['rejected'] for r in checks['negative_cases']),
        'Complete positive and negative launch checks are required')
    return evidence
