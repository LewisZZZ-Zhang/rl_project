# Execution and monitoring

Use a normal Conda environment. Authorize GPU allocation before launching jobs. Preserve full budgets, all five seeds, and fixed checkpoints; do not replace failures with favorable reruns.

During normal training/evaluation, wait1800seconds between assistant checks. During long downloads/transfers, wait600seconds. Verify startup once. Use a real sleep/timer, preserving its handle if the tool returns early; do not reinterpret an early tool return as completion. Respond to user input or actual error events without restarting healthy jobs. Waiting itself does not generate model output, but tool/platform interactions can; no platform-wide zero-token guarantee is implied.

On completion, audit artifacts, report all seeds, update results and version control. Models, traces, and videos stay outside Git. Original artifacts remain on NYUSH145 under `/data1/tz2668/projects/RL/ppo-report-clean/outputs/`, in formal_v1, formal_extreme_v1, formal_midclip_v1 and formal_lowmid_v1. Fixed demo choices are indexed in `doc/final_report/evidence/eightclip/demo_selection.csv`; this repository does not promise public hosting of those files.
