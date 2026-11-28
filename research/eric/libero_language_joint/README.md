# Shared language policy: LIBERO T1/T2/T3

Authorized transfer from Eric language-direct-v2. One shared policy for closing the top drawer, closing the microwave, and opening the top drawer, retaining pushing demonstrations. Fixed task instructions; no paraphrase study. No success gates.

Current status: cloud demonstration/runtime preparation submitted, training not started. The next stage must fit task-capable frozen Diffusion teachers and mixed language BC before actual SFT-prefix PPO. The pushing teacher is not a LIBERO teacher. protocol.json defines the preserved PPO/BC recipe and necessary native task interfaces. Native LIBERO reward replaces the pushing-only distance reward; this is not an identical environment/reward experiment.

Models, data and environments remain on Shanghai HPC. Originals of Force and IC-VFE are read-only. Await the one-shot preparation event and continue training; no background model polling.

Network asset preparation now runs on the Shanghai login node with a one-hour bound; compute nodes failed GitHub DNS. GPU training still uses Slurm. Attempt v2 emits prepare-terminal-v2.json; no failed experiment artifacts are committed.

Preparation v3 uses the existing cloud Python3.9/PyTorch2.7 CUDA12.6 installation through a private runtime-py39 virtual environment. This preserves MuJoCo2.3.7 with a supported binary wheel rather than building it against Python3.12. BDDL is pinned to LIBERO dependency1.0.1. Future offline training must use runtime-py39.
