# Pretrained text restart

Replaces the byte GRU with frozen sentence-transformers/all-MiniLM-L6-v2. Attention-mask mean pooling and L2 normalization produce 384-dimensional sentence embeddings; a 384→256 projection and LayerNorm are learned during joint BC and frozen for PPO. Instructions are encoded once and cached. Actor/Critic input remains 896 dimensions.

The old GRU PPO and evaluation jobs were cancelled at the user’s request. This run resets the actor, critic, proprio head and text projection; it retains the frozen visual encoder and state normalization. It reuses only the raw visual/state demonstration cache, not old language features or RL policies. Three tasks share weights, and pushing demonstrations remain in BC replay. No VFE.

Prepare models/dependencies on the Shanghai login node, then run fit.sbatch offline. Evaluate the resulting BC actor using bc_eval.sbatch before interpreting RL gains. parallel.sbatch starts a fresh 12-environment PPO+GAE curriculum, four workers per task, 4096 aggregate controls per update, 24/16/8/0 actual teacher prefixes and no success gates. Unchanged task reward and scoring. Dependency source modules and assets come from the existing cloud workspace; large files remain cloud-only.
