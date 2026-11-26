# Frozen no-VFE interpolation evaluations

Both evaluations use the completed 24-control SFT-prefix checkpoint from the ongoing no-VFE ablation. The actor starts training from the original BC weights, followed by PPO with a demonstration-action loss; the critic is fitted to RL returns. The no-VFE arm does not resume an actor trained with VFE.

The 6 cm and 12 cm evaluations freeze the same checkpoint, run the same three development scenes, and perform no optimizer updates. Each episode executes 24 actual frozen SFT controls followed by 176 full-action RL controls. Numeric target distance is an actor input. Progress inputs are constant-zero placeholders, and no VFE model is loaded or called.

Each directory contains the executed evaluator, wrapper, Slurm launcher and configuration. Evaluators live under `source/` in their cloud workspaces; configurations live at the workspace root. Checkpoints and runtime remain on the cloud. Results and actual videos are under `../demo/interpolation-6cm` and `../demo/interpolation-12cm`.

These are completed intermediate-checkpoint evaluations, not results for the final zero-SFT-prefix stage of the ongoing ablation.
