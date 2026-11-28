# Text-conditioned full-action policy

Status: implementation tested; BC/PPO run submitted. No scientific result yet.

The Actor and Critic receive visual512 + encoded proprio128 + text256 = 896 dimensions. There is no scalar-goal branch. A UTF-8 byte embedding (128 dimensions), GRU (256) and LayerNorm encode the entire instruction. This text encoder is learned from scratch by demonstration BC, then frozen during PPO for consistent feature caching. It is not a pretrained semantic language model.

BC uses three instruction phrasings with both digits and spelled-out English distances, for six variants per training goal. Original numerical goal columns are removed from policy inputs; dataset metadata and the environment still use distances to construct instructions and compute rewards. Actor receives text through its learned representation; Critic has a detached representation as in the existing independent-value recipe.

Initialization reuses the old visual/state weights and compatible action layers, creates new text input weights, and performs 10,000 BC updates before PPO. No trained RL policy is reused. Language-conditioned auxiliary BC continues during PPO. Frozen text encodings are cached; neither VFE nor its progress signal is used.

The actual SFT-prefix curriculum remains 24/16/8/0. **The frozen Diffusion teacher for nonzero prefixes is the legacy numerical-goal model.** Only the new RL Actor/Critic use text-only goals; this is not an end-to-end language-conditioned SFT teacher. At prefix0 all 200 actions come from the new RL policy. All stages now run their configured budgets without success-rate gates. Scores are for reporting only.

Cloud workspace copies the dependencies from the no-VFE workspace; these files go under source/, except run-config.json at workspace root. Shared environment/vision/rollout helpers remain unchanged. Force and IC-VFE originals remain read-only. Unit checks cover text-dependent actions, actor gradients into language, critic gradient isolation, cached encoding tolerance and rejection of numerical instruction inputs. Multitask competence and unseen instruction understanding remain evaluation questions.

The v2 continuation restores the v1 prefix8 policy and both Adam states, preserves learned exploration and adaptive learning rates, skips initial BC, and runs 131072 controls at prefix0. Text embeddings are cached only after loading the resumed encoder. The legacy v1 config remains a historical record; continuation-no-gates.json is the current configuration.
