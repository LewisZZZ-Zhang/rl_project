# Results: eight fixed PPO clipping ranges

80 independent runs; two tasks; five seeds per configuration; 320 fixed-checkpoint evaluations and16,000 episodes. Final scores use50 official initial states per trained policy. No failed seed or unfavorable checkpoint endpoint is discarded.

|Group|Clip|Close success (%)|Open success (%)|
|---|---:|---:|---:|
|Z|0.01|66.4 ± 38.2|3.2 ± 3.0|
|G|0.025|80.4 ± 21.2|77.6 ± 43.4|
|F|0.05|89.2 ± 13.0|99.6 ± 0.9|
|A|0.1|94.0 ± 4.5|91.6 ± 14.5|
|B|0.2|95.6 ± 7.8|70.8 ± 42.1|
|C|0.3|94.0 ± 5.7|70.8 ± 40.4|
|E|0.5|97.6 ± 1.7|71.6 ± 43.5|
|D|1.0|75.2 ± 34.4|0.4 ± 0.9|

Mean ± sample SD across five training seeds, not confidence intervals.

## Interpretation

Performance is not monotonic in clip. The highest observed closing mean is at0.5 (97.6%); the highest opening mean is at0.05 (99.6%). Neither dominates both tasks. Opening at0.025 has four strong seeds and one zero-success seed, so an improved mean can coexist with unreliable training. The extreme clips0.01 and1.0 almost fail on opening. These are descriptive observations, not significance tests, a universal optimum, or proof of a causal failure mechanism.

Reward includes task-specific shaping and is not success probability. Approximate KL and clipping fraction describe policy updates, but neither alone establishes learning quality. Closing/opening use different scenes, rewards and fixed budgets; do not interpret their comparison as isolating motion direction.

## All final seed counts (out of50)

|Condition|2201|2202|2203|2204|2205|
|---|---:|---:|---:|---:|---:|
|Z-close|47|10|50|44|15|
|G-close|43|50|29|29|50|
|F-close|47|50|50|35|41|
|A-close|50|48|44|47|46|
|B-close|48|50|50|41|50|
|C-close|48|44|49|50|44|
|E-close|48|49|48|50|49|
|D-close|23|15|50|50|50|
|Z-open|4|0|1|2|1|
|G-open|48|50|49|47|0|
|F-open|50|50|50|49|50|
|A-open|47|49|33|50|50|
|B-open|49|32|49|0|47|
|C-open|2|50|31|50|44|
|E-open|50|50|0|49|30|
|D-open|0|0|0|1|0|

## Figures included in this branch

Every condition includes a reward panel, an approximate-KL panel and a clipping-fraction panel. PNG and PDF files and the source CSV/JSON data are included. Training reward and50-state evaluation are in the individual reward panels; the paper-style composites additionally show the20 held-out initial states.

|Condition|Reward|Approximate KL|Clip fraction|
|---|---|---|---|
|Z-close|[Reward](evidence/eightclip/figures/Z-close/return.png)|[KL](evidence/eightclip/figures/Z-close/kl.png)|[Clip fraction](evidence/eightclip/figures/Z-close/clip.png)|
|G-close|[Reward](evidence/eightclip/figures/G-close/return.png)|[KL](evidence/eightclip/figures/G-close/kl.png)|[Clip fraction](evidence/eightclip/figures/G-close/clip.png)|
|F-close|[Reward](evidence/eightclip/figures/F-close/return.png)|[KL](evidence/eightclip/figures/F-close/kl.png)|[Clip fraction](evidence/eightclip/figures/F-close/clip.png)|
|A-close|[Reward](evidence/eightclip/figures/A-close/return.png)|[KL](evidence/eightclip/figures/A-close/kl.png)|[Clip fraction](evidence/eightclip/figures/A-close/clip.png)|
|B-close|[Reward](evidence/eightclip/figures/B-close/return.png)|[KL](evidence/eightclip/figures/B-close/kl.png)|[Clip fraction](evidence/eightclip/figures/B-close/clip.png)|
|C-close|[Reward](evidence/eightclip/figures/C-close/return.png)|[KL](evidence/eightclip/figures/C-close/kl.png)|[Clip fraction](evidence/eightclip/figures/C-close/clip.png)|
|E-close|[Reward](evidence/eightclip/figures/E-close/return.png)|[KL](evidence/eightclip/figures/E-close/kl.png)|[Clip fraction](evidence/eightclip/figures/E-close/clip.png)|
|D-close|[Reward](evidence/eightclip/figures/D-close/return.png)|[KL](evidence/eightclip/figures/D-close/kl.png)|[Clip fraction](evidence/eightclip/figures/D-close/clip.png)|
|Z-open|[Reward](evidence/eightclip/figures/Z-open/return.png)|[KL](evidence/eightclip/figures/Z-open/kl.png)|[Clip fraction](evidence/eightclip/figures/Z-open/clip.png)|
|G-open|[Reward](evidence/eightclip/figures/G-open/return.png)|[KL](evidence/eightclip/figures/G-open/kl.png)|[Clip fraction](evidence/eightclip/figures/G-open/clip.png)|
|F-open|[Reward](evidence/eightclip/figures/F-open/return.png)|[KL](evidence/eightclip/figures/F-open/kl.png)|[Clip fraction](evidence/eightclip/figures/F-open/clip.png)|
|A-open|[Reward](evidence/eightclip/figures/A-open/return.png)|[KL](evidence/eightclip/figures/A-open/kl.png)|[Clip fraction](evidence/eightclip/figures/A-open/clip.png)|
|B-open|[Reward](evidence/eightclip/figures/B-open/return.png)|[KL](evidence/eightclip/figures/B-open/kl.png)|[Clip fraction](evidence/eightclip/figures/B-open/clip.png)|
|C-open|[Reward](evidence/eightclip/figures/C-open/return.png)|[KL](evidence/eightclip/figures/C-open/kl.png)|[Clip fraction](evidence/eightclip/figures/C-open/clip.png)|
|E-open|[Reward](evidence/eightclip/figures/E-open/return.png)|[KL](evidence/eightclip/figures/E-open/kl.png)|[Clip fraction](evidence/eightclip/figures/E-open/clip.png)|
|D-open|[Reward](evidence/eightclip/figures/D-open/return.png)|[KL](evidence/eightclip/figures/D-open/kl.png)|[Clip fraction](evidence/eightclip/figures/D-open/clip.png)|

[One-configuration-per-figure panels and final-success comparison](../../figures/README.md) include all48 panels. All charts use real recorded data, not synthetic scores.

## Protocol and provenance

ABC were frozen first; ZD were added after ABC; EF after the five groups; G after seven groups. Each extension was frozen before its runs. The sweep was sequential, not jointly preregistered. Training uses IDs0–29; evaluations use0–49, with30–49 held out. All checkpoint choices and per-task budgets are fixed. The entire eight-group campaign passed paired-initialization, common-code, task-asset, software-version and individual-artifact audits.

[Combined audit](evidence/eightclip/campaign_audit.json) · [Per-seed CSV](evidence/eightclip/final_per_seed.csv) · [Condition CSV](evidence/eightclip/final_groups.csv) · [Demo index](evidence/eightclip/demo_selection.csv)
