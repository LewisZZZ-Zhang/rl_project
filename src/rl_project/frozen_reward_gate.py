"""Require complete actual sparse-reward engineering evidence before formal training."""
import json
from pathlib import Path
import zipfile
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.frozen_reward_train import validate_config

ARCHIVE=ROOT/'doc/results/frozen_reward/engineering_final_v1'
TRANSITIONS=ROOT/'doc/results/frozen_reward/transition_checks_v1'
REUSE=ROOT/'doc/results/frozen_reward/reuse_equivalence_v1'
CHECKS=ROOT/'doc/results/frozen_reward/launch_gate_checks_v1.json'
FORMAL=ROOT/'configs/native-5090/frozen-siglip-reward/formal.json'


def validate_engineering_evidence(config):
    validate_config(config)
    require(not config['engineering_smoke'] and config['reward_mode']=='sparse'
        and config['seeds']==[701,702,703] and config['steps']==2007040,'Wrong formal sparse protocol')
    require(ARCHIVE.is_dir(),'Complete sparse engineering archive is required')
    index=read(ARCHIVE/'archive_sha256.json')
    require(set(index)=={str(p.relative_to(ARCHIVE)) for p in ARCHIVE.rglob('*') if p.is_file() and p.name!='archive_sha256.json'},'Archive coverage is incomplete')
    for name,digest in index.items():require(sha(ARCHIVE/name)==digest,'Engineering archive changed: '+name)
    proof=read(ARCHIVE/'verification.json');smoke=proof['config'];validate_config(smoke)
    require(proof['passed'] and proof['engineering_only'] and smoke['engineering_smoke']
        and smoke['reward_mode']=='sparse' and smoke['seeds']==[997,998,999] and smoke['steps']==2048,'Invalid engineering protocol')
    allowed={'engineering_smoke','phase','seeds','steps','eval_every','retained_steps','parent_config','parent_config_sha256','bc_reuse'}
    require({k:v for k,v in smoke.items() if k not in allowed}=={k:v for k,v in config.items() if k not in allowed},'Engineering/formal learning protocol differs')
    require(proof['formal_config_sha256']==sha(FORMAL),'Engineering evidence refers to another formal protocol')
    require(proof['ppo_transitions']==6144 and proof['new_bc_initialization_updates']==0
        and proof['inherited_bc_initialization_updates']==30000,'Engineering initialization/interaction budget differs')
    require(proof['independent_replay_episodes']==360 and proof['exact_replay_pairs']==180
        and proof['probability_checked_models']==9 and proof['videos_verified'] and proof['raw_videos']==24
        and proof['demos']==8 and proof['preprocessing_and_action_parity_verified'],'Incomplete independent replay/media gate')
    require([r['seed'] for r in proof['seeds']]==[997,998,999]
        and all(r['ppo_steps']==2048 and r['bc_initialization_updates']==0
            and r['matched_pure_bc_verified'] and r['encoder_frozen'] and r['auxiliary_sampling_verified']
            and r['matched_bc_optimizer_steps']==r['auxiliary_optimizer_steps']>0 for r in proof['seeds']),
        'Missing actual model, frozen encoder or matched supervision audit')
    require(proof['matched_pure_bc_updates']==proof['auxiliary_batches']==sum(r['auxiliary_optimizer_steps'] for r in proof['seeds']),
        'Matched supervision ledger differs')
    require(proof['training_source_sha256']==config['source_sha256'],'Training source changed')
    for name,digest in proof['postprocessing_source_sha256'].items():require(sha(ROOT/name)==digest,'Postprocessing source changed: '+name)
    for name,digest in proof['protected_artifacts'].items():require(sha(ROOT/name)==digest,'Actual model or normalization changed: '+name)
    with zipfile.ZipFile(ARCHIVE/'source_inventory.zip') as z:
        require(z.namelist()==['manifest.json'],'Unexpected source inventory')
        inventory=json.loads(z.read('manifest.json'))
    require(len(inventory)==proof['files'] and sum(v['bytes'] for v in inventory.values())==proof['bytes'],'Source inventory coverage differs')
    for name,record in inventory.items():
        path=ROOT/name
        require(path.is_file() and path.stat().st_size==record['bytes'] and sha(path)==record['sha256'],'Actual engineering source artifact changed: '+name)
    require(len(proof['historical_video_references'])==2,'Missing shaped/sparse comparison provenance')
    for r in proof['historical_video_references']:
        require(sha(ROOT/r['video'])==r['video_sha256'] and sha(ROOT/r['trace'])==r['trace_sha256'],'Historical reward comparison changed')
    # Positive control: loading the saved BC must reproduce the original shaped learner exactly.
    reuse=read(REUSE/'verification.json');summary=read(REUSE/'summary.json')
    require(reuse['passed'] and reuse['engineering_only'] and reuse['ppo_transitions']==6144
        and reuse['new_initialization_updates']==0 and reuse['training_source_sha256']==sha(ROOT/'src/rl_project/frozen_reward_train.py')
        and reuse['audit_source_sha256']==sha(ROOT/'scripts/audit_frozen_reward_stage.py')
        and reuse['actual_reaudit_summary_sha256']==sha(REUSE/'summary.json')
        and summary['shaped_equivalence_verified'],'Missing initialization-reuse equivalence proof')
    require([r['seed'] for r in reuse['seeds']]==[997,998,999],'Missing shaped engineering seed')
    positive_root=ROOT/'outputs/frozen_reward/engineering_v1/shaped/runs'
    for row in reuse['seeds']:
        seed=row['seed'];run=positive_root/f'seed{seed}';e=read(REUSE/f'seed{seed}_shaped_equivalence.json')
        require(e['passed'] and all(e[k] for k in ('policy_parameters_exact','adam_state_exact','state_and_return_rms_exact',
            'episode_traces_exact','all_validation_exact','auxiliary_log_exact')),'Incomplete exact reuse proof')
        require(sha(run/'final_model.zip')==row['model_sha256'] and sha(run/'final_vecnormalize.pkl')==row['normalization_sha256']
            and sha(run/'auxiliary_batches.jsonl')==row['auxiliary_log_sha256'],'Actual positive-control artifacts changed')
    # Real success and timeout trajectories, using only training states.
    transitions=read(TRANSITIONS/'verification.json')
    require(transitions['passed'] and transitions['engineering_only'] and transitions['physical_action_steps']==936
        and transitions['ppo_transitions']==transitions['gradient_updates']==0
        and transitions['training_initial_states']==[0,28]
        and transitions['source_sha256']==sha(ROOT/'scripts/check_frozen_reward_transitions.py')
        and transitions['reward_module_sha256']==sha(ROOT/'src/rl_project/frozen_reward_train.py'),'Missing reward-transition proof')
    require({(r['state'],r['mode']) for r in transitions['episodes']}=={(s,m) for s in (0,28) for m in ('shaped','sparse')}
        and len(transitions['episodes'])==4,'Incomplete reward-transition coverage')
    for r in transitions['episodes']:
        require(r['images_and_states_exact'] and r['reward_values_exact'] and r['termination_exact']
            and sha(TRANSITIONS/r['file'])==r['sha256'],'Changed physical transition evidence')
        if r['mode']=='sparse':require(r['return_value']==float(r['state']==0),'Sparse return is not native task outcome')
    require(len(transitions['vector_checks'])==2 and all(r['time_limit_truncated'] and r['terminal_observation_preserved']
        for r in transitions['vector_checks']),'Timeout bootstrap metadata changed')
    return dict(passed=True,archive_sha256=sha(ARCHIVE/'archive_sha256.json'),formal_config_sha256=sha(FORMAL),
        gate_source_sha256=sha(Path(__file__)),reuse_proof_sha256=sha(REUSE/'verification.json'),
        transition_proof_sha256=sha(TRANSITIONS/'verification.json'),actual_inventory_files=len(inventory),
        actual_protected_artifacts=len(proof['protected_artifacts']))


def require_formal_gate(config):
    evidence=validate_engineering_evidence(config);checks=read(CHECKS)
    require(checks['passed'] and checks['positive']==evidence and checks['gate_source_sha256']==sha(Path(__file__))
        and checks['check_source_sha256']==sha(ROOT/'scripts/check_frozen_reward_launch_gate.py')
        and len(checks['negative_cases'])>=9 and all(r['rejected'] for r in checks['negative_cases']),
        'Complete positive and negative launch checks are required')
    return evidence
