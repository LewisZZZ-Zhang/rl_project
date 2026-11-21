"""Validate the paired-failure report against actual archived engineering outcomes."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read, sha, require
from compare_frozen_reward_budget_failures import build, STAGES


def main():
    """Cross-check real budget-paired trajectories, native margins, CSV and rendered labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Existing engineering comparison output')
    parser.add_argument('--evidence', type=Path, required=True, help='New verification JSON')
    args = parser.parse_args()
    require(not args.evidence.exists(), 'Do not overwrite prior validation')
    archive = ROOT/'doc/results/frozen_reward_budget/engineering_final_v1'
    summary = read(args.output/'summary.json')
    proof = read(args.output/'verification.json')
    require(proof['engineering_only'] and summary['engineering_only'], 'Expected actual engineering result')
    require(summary == build(archive, True), 'Report differs from actual archived trajectories')
    for name, digest in proof['artifacts'].items():
        require(sha(args.output/name) == digest, 'Changed generated artifact: '+name)
    for name, digest in proof['dependencies_sha256'].items():
        require(sha(ROOT/name) == digest, 'Changed comparison dependency: '+name)
    require(proof['unique_episode_pairs'] == 180 and proof['shared_bc_exact_trajectory_pairs'] == 60,
            'Missing actual episode pairs')
    rows = list(csv.DictReader((args.output/'paired_states.csv').open()))
    require(len(rows) == 180 and len({(r['seed'], r['kind'], r['mode'], r['initial_state_id']) for r in rows}) == 180,
            'Missing exported rows')
    parent = read(ROOT/summary['parent_archive']/'diagnostics.json')['episodes']
    current = read(archive/'diagnostics.json')['episodes']
    for g in summary['groups']:
        selected = [r for r in rows if r['kind'] == g['kind'] and r['mode'] == g['mode']]
        matrix = [[sum(r['short_stage']==a and r['long_stage']==b for r in selected) for b in STAGES] for a in STAGES]
        require(matrix == g['stage_matrix'] and sum(map(sum, matrix)) == 30, 'CSV and matrix differ')
        for label, records in [('short', parent), ('long', current)]:
            native = sum(r['success'] for r in records if r['kind']==g['kind'] and r['mode']==g['mode'])
            exported = sum(int(r[label+'_success']) for r in selected)
            require(native == exported == g[label+'_successes'], 'Native outcome margins differ')
    rejected = False
    try:
        build(archive, False)
    except (RuntimeError, ValueError) as exc:
        require('Wrong result scope' in str(exc), 'Unrelated formal-scope failure')
        rejected = True
    require(rejected, 'Engineering evidence accepted as formal results')
    pixels = np.asarray(Image.open(args.output/'paired_failure_stages.png').convert('RGB'))
    require(pixels.shape[0] > 500 and pixels.shape[1] > 1000 and float(pixels.std()) > 10, 'Blank or tiny plot')
    sys.path.insert(0, str(ROOT/'.runtime/report-review-tools'))
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(args.output/'paired_failure_stages.pdf')
    require(len(pdf) == 1, 'Unexpected PDF pages')
    page = pdf[0]; text = page.get_textpage().get_text_range()
    for expected in ['Engineering evidence only', 'M20 double budget', 'M19 short budget', 'deterministic', 'sampled']:
        require(expected in text, 'Missing plot label: '+expected)
    result = dict(passed=True, engineering_only=True, actual_episode_pairs=180,
                  shared_bc_exact_trajectory_pairs=60, conditions=6,
                  archive_sha256=summary['archive_sha256'], parent_archive_sha256=summary['parent_archive_sha256'],
                  engineering_rejected_as_formal=rejected, csv_matches_native_outcomes=True,
                  plot_nonblank=True, pdf_pages=1, pdf_labels_checked=True, human_visual_review=False,
                  simulator_steps=0, gradient_updates=0, dependencies_sha256=proof['dependencies_sha256'],
                  check_script_sha256=sha(Path(__file__)),
                  artifacts={p.name:sha(p) for p in args.output.iterdir() if p.is_file()})
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
