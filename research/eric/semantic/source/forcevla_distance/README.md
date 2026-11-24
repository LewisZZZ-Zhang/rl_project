# Distance pushing v1

This task uses the original horizontal closed Panda gripper to push a free block on a table. The block has a free joint; there is no attached tool and no visible target marker. All policy inputs, labels and outputs are force free.

The controller consumes seven physical channels: world translation deltas (metres, per-axis limit 0.025), world rotation-vector deltas (radians, per-axis limit 0.35), and gripper command (-1 open, +1 close). Measured state is world EEF xyz, world orientation rotvec, and actual finger opening in metres. All arms convert measured orientation to the continuous first two rotation-matrix columns, giving ten EEF features (xyz3 + rotation6 + opening1) before normalization. This avoids artificial 2π jumps at the principal rotation-vector boundary. Initial reference and history use the same ten features. Pi0 internally pads state/actions to 32 for base-checkpoint compatibility; only the seven real action channels receive loss and are exposed by inference.

All arms receive two cameras, language, current measured EEF state, and initial measured EEF state. Scalar adds command distance in metres. History adds the last ten measured EEF frames, with a causal valid-frame mask and explicit time positions (20 Hz, 0.45 seconds). GoalHistory adds a 256-wide q/k/v goal/language-conditioned attention residual over those ten tokens. Its output projection starts at zero, so History and GoalHistory have identical initial shared forward values. No history pooling occurs. The initial reference remains separate to represent progress outside the short history window. This is architecture transfer with separate fresh training, not zero-shot transfer of a force checkpoint.

Forty paired train families each appear at 5, 7.5, 10, 15 and 20 cm (200 demonstrations). Evaluation uses twenty separate scene seeds per target, with 100 ID, 100 interpolation and 40 extrapolation cases. Interpolation targets are 6.25, 8.75, 12.5, 16.25 and 18.75 cm; extrapolation is 24 and 28 cm. Physics, camera, initial robot/block state and episode duration never depend on the command within a family.

Every episode is exactly 200 control steps / 10 seconds. Scoring uses actual block displacement relative to its measured initial position over the fixed [9.5, 10.0] second window. A complete 20 Hz clock is required, and the block must remain within 2 cm of its initial table-supported height during the final window. Success requires all window samples within 1 cm or 2 cm along the push axis and lateral deviation at most 2 cm. MAE is the mean absolute along-axis displacement error in that window. Invalid/failed cases remain in success denominators; exceptions without object measurements have null MAE and explicit error coverage.

Entry points:

- `python -m forcevla_distance.collect preflight --root DATASET`: 36 held-out development teacher trials plus 5/20/28 cm two-camera previews.
- `python -m forcevla_distance.collect collect --root DATASET`: gated, resumable collection and strict validation of all 200 episodes.
- `python -m forcevla_distance.collect evalpreflight --root DATASET`: all 240 evaluation scenes checked with the physical teacher; required before formal training.
- `forcevla_distance.policy_data.prepare_assets(DATASET, ASSETS)`: hash-bound normalization from all 200 episodes.
- `scripts/train_distance.py`: matched fresh pi0_base, batch 8, accumulation 1, seed 42, 30,000 optimizer updates. Smoke uses a separate three-update namespace.
- `scripts/run_distance_pipeline.sh`: train then automatically evaluate only final checkpoint 29999 on all 240 cases.

Set `PYTHONPATH=src:packages/openpi-client/src:.`. Remote tested Python is `/data1/yp2841/forcevla-history-language-r1/env/bin/python`. Training requires a frozen `SOURCE_MANIFEST.json`, validated dataset/normalization, the 36-case development gate, and the complete 240-case feasibility gate. No formal training is admitted during ongoing validation.
