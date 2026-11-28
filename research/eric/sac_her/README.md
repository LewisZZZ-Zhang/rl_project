# SAC + HER research branch

Authorized experiment; implementation pending. No SAC result is claimed.

Start from the completed MiniLM scratch BC actor, with its visual encoder,
state encoder, frozen pretrained text encoder and 896→512→512→7 action head.
Keep the actor input unchanged. SAC replaces PPO's value head with twin
state-action Q functions and target Q functions. Replay and entropy-regularized
updates replace on-policy PPO/GAE.

HER must relabel goals through the existing text input and recompute rewards
for the same goal. Future achieved goals must come from the same episode.
Do not append simulator state or numerical goal inputs to the actor.
Native original-instruction evaluation remains separate from relabeled training.

Tasks: close top drawer, close microwave, open top drawer. Same BC starting
checkpoint as the independent Eric-mujoco-warp-ppo branch. All large assets
stay on cloud; original source projects remain read-only.
