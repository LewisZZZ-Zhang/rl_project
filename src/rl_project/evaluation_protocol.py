"""Select only complete official50 evaluations for research curves and audits."""

import json
from pathlib import Path


PROTOCOL = 'official50_every_checkpoint_v2'


def require_official50(data):
    """Reject incomplete runs, repeated subsets, or 10-episode diagnostics."""
    episodes = data['episodes']
    if not (data.get('complete') and data['planned_episodes']==50 and data['completed_episodes']==50
            and len(episodes)==50 and sorted(e['initial_state_id'] for e in episodes)==list(range(50))
            and all(e.get('repeat',0)==0 for e in episodes)
            and data.get('repeat_count',1)==1 and data.get('unique_initial_states',50)==50
            and data['successes']==sum(e['success'] for e in episodes)
            and data['success_rate']==data['successes']/50):
        raise ValueError('Research evaluation must contain official states 0..49 exactly once')


def expected_checkpoints(protocol):
    """Map each registered policy checkpoint to its unchanged normalizer."""
    total=protocol['total_timesteps']
    steps=sorted(set(protocol.get('evaluation_steps',protocol.get('development_eval_steps',[]))+[total//2]))
    return [(0,'initial_model.zip','initial_normalization.pkl','initial_evaluation/summary.json')]+[
        (step,f'step{step}/model.zip',f'step{step}/normalization.pkl',f'step{step}/evaluation/summary.json')
        for step in steps]+[(total,'final_model.zip','final_normalization.pkl','evaluation_official50/summary.json')]


def approved_evaluations(run, protocol):
    """Require replacement evidence for every checkpoint of a legacy live run."""
    run=Path(run)
    expected=expected_checkpoints(protocol)
    if protocol.get('research_evaluation_protocol')==PROTOCOL:
        entries=[dict(steps=s,model=m,normalization=n,summary=e) for s,m,n,e in expected]
    else:
        manifest=json.loads((run/'all_checkpoints_official50.json').read_text())
        if not manifest.get('complete') or manifest.get('protocol')!=PROTOCOL:
            raise ValueError('Legacy 10-episode checkpoints still need full reevaluation')
        entries=manifest['evaluations']
    if sorted(e['steps'] for e in entries)!=[s for s,_,_,_ in expected]:
        raise ValueError('Every registered checkpoint must be represented exactly once')
    for entry in entries:
        registered=next(row for row in expected if row[0]==entry['steps'])
        if entry['model']!=registered[1] or entry['normalization']!=registered[2]:
            raise ValueError('Reevaluation must use the registered model/normalizer pair')
        data=json.loads((run/entry['summary']).read_text())
        require_official50(data)
        if data.get('action_selection','deterministic')!='deterministic':
            raise ValueError('Stochastic policy diagnostics cannot replace deterministic baseline evaluation')
        if data['policy_steps']!=entry['steps'] or data['task']!=protocol['task']:
            raise ValueError('Evaluation and checkpoint task/steps differ')
        if any(e['seed'] != protocol['evaluation_seed']+e['initial_state_id'] for e in data['episodes']):
            raise ValueError('Evaluation reset seeds differ from the registered protocol')
    return entries
