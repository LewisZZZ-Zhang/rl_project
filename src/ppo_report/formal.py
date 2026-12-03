"""Frozen formal protocol, configuration validation and evaluation strata."""
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    """Identify an immutable protocol or task asset by its actual bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_groups(rows):
    """Keep training-pool and held-out results separate; empty strata stay absent."""
    groups={}
    for name,low,high in [('train',0,30),('heldout',30,50),('all',0,50)]:
        subset=[r for r in rows if low<=r['initial_state_id']<high]
        if subset:
            successes=sum(r['success'] for r in subset)
            groups[name]=dict(episodes=len(subset),successes=successes,success_rate=successes/len(subset),
                mean_return=sum(r['return_value'] for r in subset)/len(subset))
    return groups


def validate_config(config, root, probe=False):
    """Reject changed formal budgets, seeds, clipping, data splits or reward settings."""
    rollout=config['n_envs']*config['ppo']['n_steps']
    assert rollout%config['ppo']['batch_size']==0
    assert config['evaluation_steps']==sorted(set(config['evaluation_steps']))
    assert config['evaluation_steps'][-1]==config['total_timesteps']
    assert all(step>0 and step%rollout==0 for step in config['evaluation_steps'])
    if config.get('phase')!='formal':
        assert config['ppo']['clip_range']==.2
        assert config['evaluation_ids']==list(range(30))
        return
    assert not probe,'Formal runs cannot be disposable probes'
    protocol_name=config.get('protocol_path','configs/formal/protocol.json')
    assert protocol_name in ['configs/formal/protocol.json','configs/formal_extreme/protocol.json','configs/formal_midclip/protocol.json','configs/formal_lowmid/protocol.json'],'Unregistered formal protocol'
    protocol_path=Path(root)/protocol_name
    if not protocol_path.is_file():
        protocol_path=Path(root)/'provenance'/protocol_name
    assert config['protocol_sha256']==file_sha256(protocol_path),'Formal protocol changed'
    protocol=json.loads(protocol_path.read_text())
    assert config['seed'] in protocol['seeds']
    assert config['evaluation_ids']==list(range(50))
    assert config['training_ids']==list(range(30))
    assert config.get('resume_from') is None and not config.get('baseline',False)
    source=protocol['tasks'][config['task']]
    assert config['total_timesteps']==source['total_timesteps']
    assert config['evaluation_steps']==source['evaluation_steps']
    assert config['group'] in protocol['groups'],'Unknown group for registered protocol'
    assert config['ppo']['clip_range']==protocol['groups'][config['group']]
    assert {k:v for k,v in config['ppo'].items() if k!='clip_range'}==protocol['ppo_common']
    for key in ['alpha','time_cost','horizon','n_envs','vision_batch_size']:
        assert config[key]==protocol['common'][key],key
    assert config.get('reach_beta',0.)==source['reach_beta']
    if source['reach_beta']:
        assert config['reach_scale_m']==source['reach_scale_m']
    assert config['id']==f"{config['group']}-{config['task']}-seed{config['seed']}"
