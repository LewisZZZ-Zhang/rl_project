# SAC with original task instructions

The branch name is historical. The current experiment removes HER entirely.
Only the three original LIBERO instructions are used. No generated language,
no numerical joint-target text, and no object joint state extraction for goals.

Initialize from the original completed MiniLM BC actor, not the previous SAC
checkpoint. Keep the actor architecture unchanged. Native MuJoCo rendering,
native reward, normal initial states, full-episode actions. SAC twin Q networks,
replay and BC auxiliary action loss; 12 environments and 131072 controls.
Final native evaluation covers 50 initial states per task.

Entry point `train_sac.py`, with BC_WORKSPACE and SAC_OUTPUT environment
variables. The current run uses frozen visual/text features for replay reuse;
visual freezing is a per-run choice, not a requirement for future experiments.
All models/data remain on cloud. The earlier text-HER run remains in its
original cloud output and storyboard, not overwritten by this run.
