# Raw-image scratch restart

Only the frozen MiniLM text encoder is pretrained. ResNet18 vision, actor, critic, proprio projection initialize randomly. State normalization is estimated from training demonstrations. No prior robotics checkpoints or prior visual feature caches are loaded.

The three LIBERO tasks share weights. Saved simulator states are rendered before their associated actions, giving aligned raw RGB/state/action data. BC uses 10,000 updates, batch256 accumulated over two image microbatches of128; visual parameters receive gradients. Training uses demos0–44 per task, with45–49 held out. After BC, freeze the newly trained visual/text encoders, generate fresh features for direct PPO training. Evaluate the BC actor end-to-end before interpreting PPO gains. There is no teacher or SFT execution prefix: the same actor controls complete episodes from normal initial states. This fresh three-task run does not retain the prior pushing policy or its feature cache.

Runtime reuses existing145 dependencies through an isolated overlay; no new PyTorch/CUDA installation is required. Actual runtime is torch2.7.1/cu126, robosuite1.4.1, MuJoCo3.3.2, transformers4.49, diffusers0.34. Model and simulator startup passed. The physics runtime differs from the older Shanghai MuJoCo2.3.7 run; historical scores are contextual references, not a matched experiment.

Cloud workspace: /home/yl11949/server-data/physical-rl/libero-minilm-scratch-v1. Run source/run_scratch_fit.py with runtime-reuse/bin/python, CUDA_VISIBLE_DEVICES=6, LIBERO_CONFIG_PATH pointing to the workspace config and source/upstream LIBERO on PYTHONPATH. Existing cloud source modules are dependencies; this directory contains the replacement training and policy modules. Large data and checkpoints remain cloud-only.
