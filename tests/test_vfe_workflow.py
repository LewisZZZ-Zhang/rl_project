import importlib.util
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize('batch,expected_steps,fp32,progress', [(32, 582, False, False), (64, 291, False, False), (64, 291, True, False), (64, 291, True, True)])
def test_workflow_forwards_batch_and_uses_separate_output(tmp_path, monkeypatch, batch, expected_steps, fp32, progress):
    spec = importlib.util.spec_from_file_location('vfe_workflow', Path(__file__).resolve().parents[1] / 'scripts/run_libero_vfe_workflow.py')
    workflow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(workflow)
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow, 'PREP', tmp_path / 'prep')
    workflow.PREP.mkdir()
    for name in ['environment.json', 'downloads.json', 'gemma-download.json']:
        (workflow.PREP / name).write_text('{}')
    monkeypatch.setattr('sys.argv', ['workflow', '--batch-size', str(batch)] + (['--fp32-trainable-parameters'] if fp32 else []) + (['--progress-loss'] if progress else []))
    calls = []

    def fake_run(command, log):
        calls.append(command)
        if command[0] == 'bash':
            assert command[command.index('--tasks-per-batch') + 1] == str(batch)
            name = command[command.index('--exp-name') + 1]
            assert f'bs{batch}_' in name
            assert ('--fp32-trainable-parameters' in command) == fp32
            assert ('_fp32amp' in name) == fp32
            assert name.endswith('_softce_huber') == progress
            assert ('recap_style_libero_2cam_progress_loss' in command) == progress
            out = tmp_path / 'outputs' / name
            (out / 'checkpoints').mkdir(parents=True)
            (out / 'checkpoints/latest.pt').write_bytes(b'fixture')
            (out / 'run_config.json').write_text(json.dumps({'distributed': {'global_batch_size': batch}, 'loss_type': 'gaussian_soft_ce_huber' if progress else 'hard_ce', 'fp32_trainable_parameters': fp32}))
            if '--max-steps' in command:
                rows = [{'samples_per_second': 20., 'loss': 5., 'cuda_max_memory_allocated_gb': 12.}] * 8
            else:
                rows = [{'event': 'epoch_end', 'epoch': i, 'global_step': i * expected_steps // 3} for i in [1, 2, 3]]
            (out / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        else:
            out = Path(command[command.index('--output') + 1])
            out.mkdir(parents=True)
            (out / 'metrics.json').write_text(json.dumps({'frames': 6208, 'demos': 50, 'mae': .2, 'rmse': .3, 'scope': 'fixture'}))

    monkeypatch.setattr(workflow, 'run', fake_run)
    workflow.main()
    state = json.loads((workflow.PREP / 'workflow-status.json').read_text())
    assert state['stage'] == 'complete'
    assert state['steps'] == expected_steps
    assert state['batch_size'] == batch
    assert len(calls) == 4
    assert '--max-steps' not in calls[2]
