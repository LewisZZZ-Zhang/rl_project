# SAC + HER

Shared MiniLM BC actor, unchanged visual/state/text fusion and 896→512→512→7
action head. Full-episode continuous control from normal initial states.
Cloud entrypoint: `train_sac.py`; `BC_WORKSPACE` points at the completed
scratch BC workspace and `SAC_OUTPUT` at a separate experiment output folder.
Existing dependencies and original assets are reused without modification.

SAC uses independent twin Q networks with 903→512→512→1 heads, target Q
networks, learned entropy temperature, and replay of completed episodes.
12 environments, 131072 controls, batch 256, one gradient update per vector
step after 4096 warmup controls. Actor LR 3e-5, Q/temperature LR 3e-4,
gamma .99, Polyak .005, initial alpha .01, target entropy -7. Original-task
BC action loss decays from weight 1 to .1. Frozen visual/text features are
cached in replay; the state encoder and actor continue learning.

80% future HER: sample a future achieved joint position from the same
trajectory, express it as text, and replace both transition goal embeddings.
Recompute binary reward with 2 mm drawer / .02 rad microwave tolerance.
Only reward/relabeling uses the simulator's object joint state; it is not
an observation. The actor receives the new goal through its existing text
encoder, without additional dimensions. Recompute termination for the new
goal, preserving the 400-step horizon. Original-goal success does not by
itself terminate a different relabeled goal.

The numeric goal phrases constitute new goal-conditioned training; this
is not a controlled algorithm-only comparison. Final deterministic evaluation
uses the original three instructions and native LIBERO success, 50 initial
states each, with states 30–49 reported separately. No HER at evaluation.
Checkpoint and representative videos stay on cloud. Events report the first
optimizer update and terminal state. No training result is claimed yet.
