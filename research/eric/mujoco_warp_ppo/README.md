# MuJoCo Warp online PPO

Independent of Eric-sac-her, initialized from the same completed MiniLM BC
actor. Unchanged visual/state/text actor and seven-dimensional action interface.
Three LIBERO tasks, normal starts, native success thresholds, 400-control horizon.

Run `run_training.py` with `BC_WORKSPACE` and `WARP_WORKSPACE`. Existing
original-runtime assets remain read-only; Warp uses an isolated CUDA12 overlay.
The pipeline first exports the original normal-reset states (including the same
10 settling controls), then trains, then evaluates using the original native
MuJoCo runtime and instructions for 150 episodes. Training samples initial
states 0–29; evaluation includes states 30–49 separately available in rows.

384 worlds (128/task), 32 consecutive controls/world/rollout, 32 PPO updates:
393216 controls. Per-world GAE gamma .99/lambda .95; 2 optimization epochs,
minibatch512, actor3e-6/value3e-4. BC auxiliary weight1→.1. The full-rollout
post-update KL limit .03 rolls back the actor/Adam while retaining value updates.
This batch configuration is not identical to the earlier 12-world PPO run.

GPU OSC preserves original position/orientation scaling, gains, nullspace
control, gripper integration and actuator limits. Renderer selects visual
geometry group1; ray-traced lighting still differs from the original images.
Native final evaluation measures the resulting policy under the original renderer.
No policy learning or success result is claimed by the earlier bootstrap tests.

Measure complete control-step sampling throughput, not raw physics substeps.
First-update and terminal events report progress without model polling.
Large data, checkpoints and full output remain on cloud.
