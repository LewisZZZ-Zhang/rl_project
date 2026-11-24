# Frozen SFT prefix, direct action RL suffix

[Watch the task demonstrations](../task_demo/index.html): recorded teacher rollouts for 5, 10 and 20 cm goals.

The horizontal-distance task is copied from Force. The source project is read-only. The copied environment and native success scorer are unchanged. Both policies omit FT sensor input.

A frozen visual Diffusion Policy executes the SFT prefix from the normal task reset. At handoff, an independent goal-conditioned visual policy generates the entire seven-dimensional control action at every step. PPO updates its visual encoder, actor and critic. No diffusion inference occurs after handoff; no candidate restriction, residual correction or denoiser update is involved.

The independent policy inherits a **copy** of the SFT visual encoder and initializes its action readout using the existing 200 successful demonstrations (40,000 controls). The resulting direct BC baseline is a separate policy and must be reported separately from the original Diffusion SFT. Both SFT and RL interactions count toward experiment cost.

## Curriculum and evidence

Start with 160 actual SFT controls and 40 direct RL controls, then reduce the prefix through 128, 96, 64, 32, 16 and zero. Advance only when a fixed final checkpoint achieves at least 10/12 development successes. Log the actual handoff state: proximity to success is a measurement, not an assumption. Each stage has 32,768 RL control steps; stop if the gate fails.

The native scorer measures actual object displacement, final 0.5-second stability, lateral motion and support. Simulator object state supplies dense training reward and evaluation only, never policy observations. A single seed and twelve reused development cases are an exploratory experiment, not an independent test. Historical SFT scores are not a newly matched baseline. This directory publishes implementation, not experiment results.

## Private experiment workspace

Copy `source/` into an independent workspace with these external assets:

- `sft.pt`: the existing visual Diffusion EMA checkpoint at step 10,000; never write to the source weights.
- `deps/`: private dependency directory or read-only link. Runtime requires PyTorch, torchvision, diffusers, h5py, NumPy, SciPy, MuJoCo and robosuite 1.5.2.
- Saved demonstration HDF5 files; pass their directory with `train_direct.py --data`. The deployment default refers to the private 146 workspace.

Set `PYTHONDONTWRITEBYTECODE=1`, private cache directories, and `PYTHONPATH` to `source/` and `deps/`. `test_action_policy.py` verifies bounded physical actions, exact PPO action likelihoods, trainable visual/goal/action/value networks, and SFT independence. It does not claim task success. `run_direct.py` runs the finite pipeline on CPU with a free GPU for EGL rendering and writes an atomic terminal event. Register a unique completion/failure event before launch; do not poll with the model while waiting.

Checkpoints, demonstrations, caches, logs and experiment results are external and must not be committed. Preserve copied-source provenance in `SOURCE.json`, the direct-method manifest and the included Diffusion Policy license. Completed substantive evaluations belong in the local research storyboard; failed results must not be pushed.

[General task-progress direction](../progress/GENERAL_PROGRESS_PROTOCOL.json): use one shared instruction/reference-conditioned IC-VFE semantic estimator. The earlier task-specific distance progress prototype is retired. IC-VFE source stays read-only.
