# MuJoCo Warp online PPO branch

Independent of Eric-sac-her. Use the existing MiniLM BC actor and the same
three LIBERO tasks, visual observations, 7D Cartesian action interface,
native success conditions and 400-control horizon. Full-episode PPO + GAE.

Current status: bootstrap only, not a PPO implementation or training result.
Export original scenes with the original runtime. A cloud dependency overlay
adds MuJoCo Warp without modifying existing environments. Test 128 worlds
and two 128x128 cameras per task, recording physics and rendering throughput
separately. Dependencies/data/checkpoints remain in the cloud.

Next: batched OSC controller, independent reset/state histories and visual
policy integration; choose useful concurrency from end-to-end throughput.
Do not represent physics-only steps as policy-control throughput. Warp's
renderer differs from the original renderer; inspect actual policy images
before interpreting any BC-initialized learning result.

SAC and Warp PPO start from the same BC checkpoint. They change both the
learning algorithm and the sampling backend, so a difference in results
describes these complete pipelines rather than isolating one algorithm.
