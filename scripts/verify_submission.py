"""Verify the complete submitted eight-group evidence using only the standard library."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    """Read a JSON record relative to the submission root."""
    return json.loads((ROOT / path).read_text())


def close(actual, expected):
    """Reject numerical disagreement beyond stored floating-point precision."""
    assert math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-10), (actual, expected)


def main():
    """Check hashes, frozen configurations, all seeds, summary arithmetic and documentation."""
    manifest = load('SUBMISSION_MANIFEST.json')
    for item in manifest['files'] + manifest.get('presentation_files', []):
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest() == item['sha256'], item['path']
    files = {item['path']: item for item in manifest['files']}
    prefix = 'doc/final_report/evidence/eightclip/'
    audit = load(prefix+'campaign_audit.json')
    assert audit['passed'] and audit['runs']==80 and audit['conditions']==16
    assert audit['checkpoint_evaluations']==320 and audit['evaluation_episodes']==16000
    # Audit records identify experiment-time files, before submission metadata edits.
    for batch, expected in audit['protocols_sha256'].items():
        item = files[f'provenance/configs/{batch}/protocol.json']
        assert item.get('source_sha256', item['sha256']) == expected
    sources = {item['id']: item for item in audit['sources']}
    assert len(sources) == 80
    seeds = list(csv.DictReader((ROOT/prefix/'final_per_seed.csv').open()))
    groups = list(csv.DictReader((ROOT/prefix/'final_groups.csv').open()))
    assert len(seeds)==80 and len(groups)==16
    ids=set()
    for batch in ['formal','formal_extreme','formal_midclip','formal_lowmid']:
        queue=load(f'provenance/configs/{batch}/queue.json')
        for item in queue['runs']:
            config=load('provenance/'+item['config']);ids.add(config['id'])
            assert hashlib.sha256((ROOT/'provenance'/item['config']).read_bytes()).hexdigest()==item['config_sha256']
            assert config['ppo']['clip_range']==manifest['groups'][config['group']]
    assert ids=={r['id'] for r in seeds}
    index=load('configs/index.json')
    assert len(index)==80 and {entry['id'] for entry in index}==ids
    import sys
    sys.path.insert(0,str(ROOT/'src'))
    from ppo_report.formal import validate_config
    for entry in index:
        path=ROOT/entry['config']; original=ROOT/entry['original_config']
        assert path.read_bytes()==original.read_bytes()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        config=load(entry['config']);validate_config(config,ROOT)
        source = files[entry['original_config']]
        assert source.get('source_sha256', source['sha256']) == sources[entry['id']]['config_sha256']
        assert (config['id'],config['group'],config['ppo']['clip_range'],config['task'],config['seed']) == (entry['id'],entry['group'],entry['clip'],entry['task'],entry['seed'])
    for row in seeds:
        audit_path = prefix+'audits/'+row['id'].lower().replace('-','_')+'.json'
        assert hashlib.sha256((ROOT/audit_path).read_bytes()).hexdigest() == sources[row['id']]['audit_sha256']
        run=load(audit_path)
        assert run['passed'] and run['checkpoint_count']==4 and run['evaluation_episodes']==200
        final=run['evaluations'][-1]
        assert final['successes']==int(row['successes'])
        close(final['successes']/50,row['success_rate'])
    for group in groups:
        rows=[r for r in seeds if r['condition']==group['condition']]
        assert sorted(int(r['seed']) for r in rows)==list(range(2201,2206))
        for field in ['success_rate','mean_return','train_success_rate','heldout_success_rate','timeout_rate','all_episode_steps']:
            values=[float(r[field]) for r in rows]
            close(statistics.mean(values),group[field+'_mean'])
            close(statistics.stdev(values),group[field+'_sample_std'])
        for row in rows:
            close(.6*float(row['train_success_rate'])+.4*float(row['heldout_success_rate']),row['success_rate'])
        for metric in ['return','kl','clip']:
            assert (ROOT/prefix/'figures'/group['condition']/(metric+'.pdf')).stat().st_size>0
    assert {p.stem for p in (ROOT/'figures').glob('config_*.pdf')} == {f'config_{g.lower()}' for g in manifest['groups']}
    assert not (ROOT/'figures/open_ab.pdf').exists() and not (ROOT/'figures/close_ab.pdf').exists()
    definitions=0
    for folder in ['src','scripts','tests']:
        for path in (ROOT/folder).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    definitions+=1
                    assert ast.get_docstring(node),(path,node.lineno,node.name)
    print(f'PASS:80runs,16conditions,320evaluations,16000episodes,48panels; {definitions} documented definitions.')
    print('Raw videos/checkpoints are external; this verifies submitted evidence, not their original bytes.')


if __name__=='__main__':
    main()
