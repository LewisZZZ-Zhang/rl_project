"""Only a complete independent doubled-budget engineering archive enables formal runs."""
from rl_project.paths import ROOT
from rl_project.bc_lr_train import read,digest,require


def require_formal_gate(config):
    base=ROOT/'doc/results/aux_bc_budget/libero_preflight'
    require(base.is_dir(),'Complete and archive the doubled-budget engineering gate first')
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete engineering archive')
    for name,value in hashes.items():require(digest(base/name)==value,'Changed budget engineering evidence: '+name)
    proof=read(base/'verification.json')
    require(proof['passed'] and proof['engineering_only'] and proof['seeds']==[997,998,999]
        and proof['steps_per_seed']==4096 and proof['exact_prefix_steps']==2048
        and proof['prefix_seeds_exact']==3 and proof['independent_prefix_evaluation_episodes']==30
        and proof['repeated_policy_episodes']==360 and proof['exact_trajectory_pairs']==180
        and proof['probability_models_checked']==9 and proof['matched_bc_controls_verified']==3
        and proof['new_initialization_updates']==0 and proof['storage_scope']=='single_host',
        'Incomplete budget engineering checks')
    for name,value in proof['frozen_source_sha256'].items():require(digest(ROOT/name)==value,'Budget learner or verification source changed: '+name)
    require(config['steps']==2007040 and config['seeds']==[701,702,703]
            and config['budget_extension']['factor']==2 and config['budget_extension']['prefix_steps']==1003520,
            'Unplanned formal budget or seeds')
    return digest(base/'verification.json')
