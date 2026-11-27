"""Audit fixed-checkpoint diagnostics without treating them as baseline scores."""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from rl_project.evaluation_protocol import require_official50


def audit(output):
    """Check source hashes, all 200 traces, seeds and diagnostic videos."""
    read = lambda path: json.loads(path.read_text())
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protocol, result = read(output/'protocol.json'), read(output/'result.json')
    source = Path(protocol['source_run'])
    assert result['complete'] and len(result['cases']) == 4
    assert sha(source/'protocol.json') == protocol['source_protocol_sha256']
    assert result['references'] == protocol['references']
    for reference in result['references']:
        path = source/reference['summary']
        require_official50(read(path))
        assert sha(path) == reference['sha256']
    assert len({case['case'] for case in result['cases']}) == 4
    videos = traces = 0
    for case, registered in zip(result['cases'], protocol['cases']):
        assert [case['case'],case['model'],case['normalization'],case['std_override'],case['deterministic']] == registered
        for field in ('model','normalization'):
            assert sha(source/case[field]) == case[field+'_sha256']
        assert case['source_files_unchanged'] and case['normalization_unchanged']
        path = output/case['summary']
        evaluation = read(path)
        require_official50(evaluation)
        assert evaluation['task'] == protocol['task']
        assert evaluation['successes'] == case['successes']
        assert evaluation['action_selection'] == ('deterministic' if case['deterministic'] else 'stochastic')
        assert len({e['trace'] for e in evaluation['episodes']}) == 50
        for episode in evaluation['episodes']:
            assert episode['seed'] == protocol['seed'] + episode['initial_state_id']
            trace = path.parent/episode['trace']
            assert sha(trace) == episode['trace_sha256']
            with np.load(trace) as data:
                assert data['actions'].shape == (episode['steps'],7)
                assert data['state'].shape == (episode['steps']+1,8)
                assert np.isfinite(data['actions']).all() and np.isfinite(data['state']).all()
                assert data['success'][-1] == episode['success'] and not data['success'][:-1].any()
                assert episode['return_value'] == float(episode['success'])
                assert episode['success'] or episode['steps'] == protocol['horizon']
            traces += 1
            assert bool(episode['video']) == (episode['initial_state_id'] in (30,31,32))
            if episode['video']:
                with imageio.get_reader(path.parent/episode['video']) as reader:
                    assert reader.count_frames() == episode['steps']+1
                videos += 1
    assert traces == 200 and videos == 12
    report = dict(passed=True,scope='fixed_checkpoint_diagnostics_only',verified_traces=traces,
                  verified_videos=videos,reference_evaluations=2,episodes_per_case=50,
                  source_hashes_verified=True,experiment_success_rate=None)
    (output/'artifact_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    audit(parser.parse_args().output)
