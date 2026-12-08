# Visual PPO: eight clipping ranges for drawer manipulation

Eight configurations, two independently trained tasks, five seeds each: **80 complete training runs**, 320 fixed-checkpoint evaluations and 16,000 episodes. All failed seeds are retained.

|Clip (group)|Close success (%)|Open success (%)|
|---|---:|---:|
|0.01 (Z)|66.4 ± 38.2|3.2 ± 3.0|
|0.025 (G)|80.4 ± 21.2|77.6 ± 43.4|
|0.05 (F)|89.2 ± 13.0|99.6 ± 0.9|
|0.1 (A)|94.0 ± 4.5|91.6 ± 14.5|
|0.2 (B)|95.6 ± 7.8|70.8 ± 42.1|
|0.3 (C)|94.0 ± 5.7|70.8 ± 40.4|
|0.5 (E)|97.6 ± 1.7|71.6 ± 43.5|
|1.0 (D)|75.2 ± 34.4|0.4 ± 0.9|

Mean ± sample SD over five independently trained policies; each final policy is evaluated on 50 official initial states. These descriptive results do not establish significance or a universal optimum. The eight values were added sequentially, not jointly preregistered.

## Read the submission

Start with [Configurations A–G and Z](configs/README.md). Letters retain their original clip values.

- [Results and interpretation](doc/final_report/EIGHTCLIP_RESULTS.md)
- [Per-seed results](doc/final_report/evidence/eightclip/final_per_seed.csv) and [condition summaries](doc/final_report/evidence/eightclip/final_groups.csv)
- [Paper-style figures, including final success](figures/)
- [Individual metric panels and curve data](doc/final_report/evidence/eightclip/figures/)
- [Experiment audit](doc/final_report/evidence/eightclip/campaign_audit.json)
- [Paper, slides and source](https://github.com/LewisZZZ-Zhang/RL-Project-Paper) (separate repository; paper evidence pinned to experiment commit `e84d1a44279f38d11151849c128e2501aa28daee`)

## Structure

```text
src/ppo_report/       Environment, frozen vision, PPO training/evaluation
configs/A/ … Z/      Eight group directories; 10 runnable configs each
configs/index.json   Group, clip, task, seed and source/hash mapping
provenance/configs/  Protocol batches and preliminary parameter settings
third_party/LIBERO/   Pinned upstream submodule
scripts/             Train, runtime check, historical audit, evidence check, plots
tests/               Reward/model invariants and frozen-protocol guards
environments/        Normal Conda setup and original pip dependency snapshot
doc/final_report/    Results, audits, learning curves and source data
SUBMISSION_MANIFEST.json  Source commit and content hashes
```

## Verify and plot results

Verify file hashes, all 80 configurations, audit records, summary statistics and documentation using the Python standard library:

```bash
python3 scripts/verify_submission.py
```

Regenerate the eight configuration figures and final-success comparison from the included data:

```bash
python scripts/plot_results.py
```

Plotting requires NumPy and matplotlib and writes to `outputs/submission_figures/`. Neither command trains or evaluates policies.

## Run one frozen configuration

Clone the submission branch, then follow [environment setup](environments/README.md).

```bash
git clone --branch submission-eight-clips --recurse-submodules https://github.com/LewisZZZ-Zhang/rl_project.git
cd rl_project
```

Repository access is required if it is private.

```bash
conda activate rl-report-submission
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
# Select the physical GPU for this run.
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
python scripts/train.py --config configs/G/open_seed2201.json --output outputs/reproduction/g_open_seed2201
```

Use a fresh output path. This trains the full 786,432-step opening budget, then evaluates four fixed checkpoints 50 times each, saving models, normalization, metrics, traces and videos. Closing uses 249,856 steps. Training initial IDs 0–29; evaluation IDs 0–49 with 30–49 held out. Official success ends the episode; timeout 400 actions. No checkpoint selection, adaptive clip, BC, VFE, language or Transformer is used. Two frozen ResNet views + 8 robot features feed separate actor/critic MLPs. Use [the configuration index](configs/README.md) for all eight groups. Protocol batches are under `provenance/configs/`.

```bash
python -m unittest discover -s tests
```

Resource setup is separate from algorithm settings. If hardware cannot accommodate one frozen run, use a suitable machine rather than changing minibatch/rollout while claiming an identical rerun. Seeds do not ensure bitwise equality across hardware.

## Sources

PPO/GAE uses Stable-Baselines3; simulation and assets use LIBERO, MuJoCo and robosuite; the visual encoder uses torchvision/ResNet. Third-party material retains its upstream licensing.

The preliminary configurations record the budget and reward settings used to define the formal experiments. They are excluded from the 80 formal runs. `provenance/configs/` contains the protocol batches. Protocol and configuration hashes identify the submitted files.

Figures are included under `figures/`; results, audits and curve data are under `doc/final_report/`. Raw checkpoints, episode traces and videos are external. Audit hashes describe the original experiment files. In `SUBMISSION_MANIFEST.json`, `sha256` identifies each submitted file and `source_sha256`, where present, identifies its original experiment version.

## Consistent figure layout

[Eight configuration figures](figures/README.md) use the same format: one clip configuration per figure, closing left/opening right, and reward/KL/clip fraction in the top/middle/bottom rows. A and B are separate figures, just like the other six configurations. The final-success comparison remains a separate summary.
