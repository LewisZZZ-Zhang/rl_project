"""Independently check completed native PPO artifacts before report publication."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import imageio.v2 as imageio
import numpy as np

from rl_project.evaluation_protocol import approved_evaluations, require_official50


def audit(run, final_only=False):
    """Verify fixed budget, official states, terminal traces and actual video frames."""
    result = json.loads((run / "result.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    final = result["official50"]
    checks = dict(complete=result["complete"], exact_budget=result["steps"] == protocol["total_timesteps"],
                  official50=final["completed_episodes"] == 50 and
                  sorted(e["initial_state_id"] for e in final["episodes"]) == list(range(50)),
                  trace_hashes=True, video_frames=True, native_returns=True, checkpoint_hashes=True)
    assert final == json.loads((run / "evaluation_official50/summary.json").read_text())
    require_official50(final)
    if protocol.get('deterministic_computation',False):
        computation = protocol['computation_policy']
        checks['deterministic_computation_registered'] = bool(
            computation['requested'] and computation['algorithms_enabled']
            and computation['cublas_workspace_config']==':4096:8')
    approved = ([dict(steps=protocol['total_timesteps'],model='final_model.zip',normalization='final_normalization.pkl',
                      summary='evaluation_official50/summary.json')] if final_only else approved_evaluations(run, protocol))
    if not final_only:
        checks['every_research_checkpoint_official50'] = True
    if protocol['initialization'] == 'bc':
        bc = json.loads((run/'bc_initialization.json').read_text())
        rows = [json.loads(line) for line in (run/'bc_metrics.jsonl').read_text().splitlines()]
        checks['bc_initialization'] = bool(
            bc == protocol['bc_initialization'] and bc['complete'] and bc['task'] == protocol['task']
            and bc['epochs'] == protocol['bc']['epochs'] and rows == bc['metrics']
            and len(rows) == bc['epochs'] + 1 and rows[-1]['epoch'] == bc['epochs']
            and bc['critic_heads_and_log_std_unchanged'] and bc['ppo_optimizer_empty']
            and bc['ppo_steps'] == 0 and not protocol['auxiliary_bc']
            and not bc['dataset']['engineering_only'])
    if protocol["phase"] == "formal_five_seed" and protocol.get('research_evaluation_protocol') != 'official50_every_checkpoint_v2':
        heldout = result["heldout50"]
        assert heldout == json.loads((run / "evaluation_heldout50/summary.json").read_text())
        checks["formal_heldout50"] = heldout["completed_episodes"] == 50 and {
            (e["initial_state_id"], e["repeat"]) for e in heldout["episodes"]
        } == {(sid, repeat) for sid in range(40, 50) for repeat in range(5)}
    for name, key in (("final_model.zip", "final_model_sha256"),
                      ("final_normalization.pkl", "final_norm_sha256")):
        checks["checkpoint_hashes"] &= hashlib.sha256((run / name).read_bytes()).hexdigest() == result[key]
    videos = 0
    for entry in approved:
        path = run / entry['summary']
        evaluation = json.loads(path.read_text())
        require_official50(evaluation)
        if protocol.get('freeze_state_normalization',False):
            with (run/'initial_normalization.pkl').open('rb') as stream: initial_norm=pickle.load(stream)
            with (run/entry['normalization']).open('rb') as stream: current_norm=pickle.load(stream)
            first,last=initial_norm.obs_rms['state'],current_norm.obs_rms['state']
            checks['frozen_state_statistics']=checks.get('frozen_state_statistics',True) and bool(
                not initial_norm.training and not current_norm.training and first.count==last.count
                and np.array_equal(first.mean,last.mean) and np.array_equal(first.var,last.var))
        for field in ('model', 'normalization'):
            if field+'_sha256' in entry:
                checks['checkpoint_hashes'] &= hashlib.sha256((run/entry[field]).read_bytes()).hexdigest()==entry[field+'_sha256']
        assert evaluation["complete"] and len(evaluation["episodes"]) == evaluation["planned_episodes"]
        assert sum(e["success"] for e in evaluation["episodes"]) == evaluation["successes"]
        assert evaluation["success_rate"] == evaluation["successes"] / evaluation["completed_episodes"]
        assert len({e["trace"] for e in evaluation["episodes"]}) == evaluation["completed_episodes"]
        for episode in evaluation["episodes"]:
            trace = path.parent / episode["trace"]
            checks["trace_hashes"] &= hashlib.sha256(trace.read_bytes()).hexdigest() == episode["trace_sha256"]
            with np.load(trace) as values:
                checks["native_returns"] &= bool(
                    episode["return_value"] == float(episode["success"])
                    and values["success"][-1] == episode["success"]
                    and not values["success"][:-1].any()
                    and values["actions"].shape == (episode["steps"], 7)
                    and values["state"].shape == (episode["steps"] + 1, 8)
                    and np.isfinite(values["actions"]).all() and np.isfinite(values["state"]).all()
                    and (episode["success"] or episode["steps"] == protocol["horizon"]))
            if episode["video"]:
                with imageio.get_reader(path.parent / episode["video"]) as reader:
                    checks["video_frames"] &= reader.count_frames() == episode["steps"] + 1
                videos += 1
    assert all(checks.values()), checks
    data = dict(passed=True, checks=checks, verified_videos=videos, engineering_only=False,
                scope='final_official50_only' if final_only else 'all_registered_checkpoints_official50')
    name='final_artifact_audit.json' if final_only else 'artifact_audit.json'
    (run / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


def main():
    """Audit only the explicit completed run, without changing its results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument('--final-only',action='store_true',help='Audit final50 separately while earlier checkpoints await reevaluation')
    args=parser.parse_args()
    audit(args.run,args.final_only)


if __name__ == "__main__":
    main()
