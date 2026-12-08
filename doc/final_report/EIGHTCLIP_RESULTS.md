# Results: eight fixed PPO clipping ranges

80 independent runs; two tasks; five seeds per configuration; 320 fixed-checkpoint evaluations and16,000 episodes. Final scores use50 official initial states per trained policy. No failed seed or unfavorable checkpoint endpoint is discarded.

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

Mean ± sample SD across five training seeds, not confidence intervals.

## Interpretation

Performance is not monotonic in clip. The highest observed closing mean is at0.5 (97.6%); the highest opening mean is at0.05 (99.6%). Neither dominates both tasks. Opening at0.025 has four strong seeds and one zero-success seed, so an improved mean can coexist with unreliable training. The extreme clips0.01 and1.0 almost fail on opening. These are descriptive observations, not significance tests, a universal optimum, or proof of a causal failure mechanism.

Reward includes task-specific shaping and is not success probability. Approximate KL and clipping fraction describe policy updates, but neither alone establishes learning quality. Closing/opening use different scenes, rewards and fixed budgets; do not interpret their comparison as isolating motion direction.

## All final seed counts (out of50)

|Condition|2201|2202|2203|2204|2205|
|---|---:|---:|---:|---:|
|Close, 0.01 (Z)|47|10|50|44|15|
|Close, 0.025 (G)|43|50|29|29|50|
|Close, 0.05 (F)|47|50|50|35|41|
|Close, 0.1 (A)|50|48|44|47|46|
|Close, 0.2 (B)|48|50|50|41|50|
|Close, 0.3 (C)|48|44|49|50|44|
|Close, 0.5 (E)|48|49|48|50|49|
|Close, 1.0 (D)|23|15|50|50|50|
|Open, 0.01 (Z)|4|0|1|2|1|
|Open, 0.025 (G)|48|50|49|47|0|
|Open, 0.05 (F)|50|50|50|49|50|
|Open, 0.1 (A)|47|49|33|50|50|
|Open, 0.2 (B)|49|32|49|0|47|
|Open, 0.3 (C)|2|50|31|50|44|
|Open, 0.5 (E)|50|50|0|49|30|
|Open, 1.0 (D)|0|0|0|1|0|

## Figures included in this branch

Every condition includes a reward panel, an approximate-KL panel and a clipping-fraction panel. PNG and PDF files and the source CSV/JSON data are included. Training reward and50-state evaluation are in the individual reward panels; the paper-style composites additionally show the20 held-out initial states.

|Condition|Reward|Approximate KL|Clip fraction|
|---|---|---|---|
|Close, 0.01 (Z)|[Reward](evidence/eightclip/figures/Z-close/return.png)|[KL](evidence/eightclip/figures/Z-close/kl.png)|[Clip fraction](evidence/eightclip/figures/Z-close/clip.png)|
|Close, 0.025 (G)|[Reward](evidence/eightclip/figures/G-close/return.png)|[KL](evidence/eightclip/figures/G-close/kl.png)|[Clip fraction](evidence/eightclip/figures/G-close/clip.png)|
|Close, 0.05 (F)|[Reward](evidence/eightclip/figures/F-close/return.png)|[KL](evidence/eightclip/figures/F-close/kl.png)|[Clip fraction](evidence/eightclip/figures/F-close/clip.png)|
|Close, 0.1 (A)|[Reward](evidence/eightclip/figures/A-close/return.png)|[KL](evidence/eightclip/figures/A-close/kl.png)|[Clip fraction](evidence/eightclip/figures/A-close/clip.png)|
|Close, 0.2 (B)|[Reward](evidence/eightclip/figures/B-close/return.png)|[KL](evidence/eightclip/figures/B-close/kl.png)|[Clip fraction](evidence/eightclip/figures/B-close/clip.png)|
|Close, 0.3 (C)|[Reward](evidence/eightclip/figures/C-close/return.png)|[KL](evidence/eightclip/figures/C-close/kl.png)|[Clip fraction](evidence/eightclip/figures/C-close/clip.png)|
|Close, 0.5 (E)|[Reward](evidence/eightclip/figures/E-close/return.png)|[KL](evidence/eightclip/figures/E-close/kl.png)|[Clip fraction](evidence/eightclip/figures/E-close/clip.png)|
|Close, 1.0 (D)|[Reward](evidence/eightclip/figures/D-close/return.png)|[KL](evidence/eightclip/figures/D-close/kl.png)|[Clip fraction](evidence/eightclip/figures/D-close/clip.png)|
|Open, 0.01 (Z)|[Reward](evidence/eightclip/figures/Z-open/return.png)|[KL](evidence/eightclip/figures/Z-open/kl.png)|[Clip fraction](evidence/eightclip/figures/Z-open/clip.png)|
|Open, 0.025 (G)|[Reward](evidence/eightclip/figures/G-open/return.png)|[KL](evidence/eightclip/figures/G-open/kl.png)|[Clip fraction](evidence/eightclip/figures/G-open/clip.png)|
|Open, 0.05 (F)|[Reward](evidence/eightclip/figures/F-open/return.png)|[KL](evidence/eightclip/figures/F-open/kl.png)|[Clip fraction](evidence/eightclip/figures/F-open/clip.png)|
|Open, 0.1 (A)|[Reward](evidence/eightclip/figures/A-open/return.png)|[KL](evidence/eightclip/figures/A-open/kl.png)|[Clip fraction](evidence/eightclip/figures/A-open/clip.png)|
|Open, 0.2 (B)|[Reward](evidence/eightclip/figures/B-open/return.png)|[KL](evidence/eightclip/figures/B-open/kl.png)|[Clip fraction](evidence/eightclip/figures/B-open/clip.png)|
|Open, 0.3 (C)|[Reward](evidence/eightclip/figures/C-open/return.png)|[KL](evidence/eightclip/figures/C-open/kl.png)|[Clip fraction](evidence/eightclip/figures/C-open/clip.png)|
|Open, 0.5 (E)|[Reward](evidence/eightclip/figures/E-open/return.png)|[KL](evidence/eightclip/figures/E-open/kl.png)|[Clip fraction](evidence/eightclip/figures/E-open/clip.png)|
|Open, 1.0 (D)|[Reward](evidence/eightclip/figures/D-open/return.png)|[KL](evidence/eightclip/figures/D-open/kl.png)|[Clip fraction](evidence/eightclip/figures/D-open/clip.png)|

[One-configuration-per-figure panels and final-success comparison](../../figures/README.md) include all48 panels. All charts use real recorded data, not synthetic scores.

## Protocol and provenance

ABC were frozen first; ZD were added after ABC; EF after the five groups; G after seven groups. Each extension was frozen before its runs. The sweep was sequential, not jointly preregistered. Training uses IDs0–29; evaluations use0–49, with30–49 held out. All checkpoint choices and per-task budgets are fixed. The entire eight-group campaign passed paired-initialization, common-code, task-asset, software-version and individual-artifact audits.

[Combined audit](evidence/eightclip/campaign_audit.json) · [Per-seed CSV](evidence/eightclip/final_per_seed.csv) · [Condition CSV](evidence/eightclip/final_groups.csv) · [Demo index](evidence/eightclip/demo_selection.csv)
