"""Refuse formal frozen-vision training before complete real-environment evidence."""
from pathlib import Path
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require


def require_formal_gate(config):
    base=ROOT/'doc/results/frozen_bc/libero_preflight'
    require(base.exists(),'Formal training requires completed native224 BC/PPO, matched pure-BC, replay and video engineering archive')
    hashes=read(base/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete formal launch evidence')
    for name,digest in hashes.items():require(sha(base/name)==digest,'Changed formal launch evidence')
    proof=read(base/'verification.json')
    require(proof['passed'] and proof['engineering_only'] and proof['gate_source_sha256']==sha(Path(__file__)), 'Unverified frozen-vision launch gate')
    require(proof['training_source_sha256']==config['source_sha256'] and proof['visual_input_contract']==config['visual_input_contract'], 'Engineering and formal implementation differ')
    require([r['seed'] for r in proof['seeds']]==[997,998,999]
        and all(r['ppo_steps']==2048 and r['bc_initialization_updates']==10000 and r['policy_parameters']==829455
            and r['auxiliary_sampling_verified'] and r['matched_pure_bc_verified'] and r['encoder_frozen'] for r in proof['seeds']),
        'Require three full BC initializations and matched auxiliary/pure-BC engineering runs')
    require(proof['independent_replay_episodes']==360 and proof['exact_replay_pairs']==180
        and proof['probability_checked_models']==9 and proof['videos_verified'] and proof['preprocessing_and_action_parity_verified'],
        'Missing independent replay, probability, video or visual consistency evidence')
    require(config['seeds']==[701,702,703] and config['steps']==2007040 and not config['engineering_smoke'], 'Wrong formal seeds or budget')
