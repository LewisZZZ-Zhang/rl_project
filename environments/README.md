# Environment

Linux/NVIDIA CUDA + EGL are required for simulator training. Create a normal Conda environment; do not copy another machine's installed environment.

```bash
conda env create -f environments/environment.yml
conda activate rl-report-submission
python -m pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r environments/requirements.txt
python -m pip install --no-deps -e .
git submodule update --init --recursive
```

The pip snapshot is the recorded original environment, including transitive dependencies; the small Conda file provides Python and ffmpeg. The installation recipe has not been tested in a fresh environment as part of submission cleanup. No training was rerun. Core versions: PyTorch2.7.1+cu126, torchvision0.22.1+cu126, SB3 2.4.1, NumPy1.23.5, MuJoCo2.3.7, robosuite1.4.0. NVIDIA driver/EGL support is supplied by the host. Do not silently upgrade algorithm dependencies.

LIBERO is imported from the pinned submodule by project code, so no separate editable LIBERO installation is necessary. Its BDDL files, initial states and simulation assets are required. PPO uses no demonstration dataset and no BC; frozen ResNet-18 ImageNet weights are downloaded by torchvision on first use. Offline execution requires those weights to be cached beforehand.

Historical audit scripts check the original registered Conda prefixes; they audit original artifacts, not arbitrary paths of fresh reruns. `verify_submission.py` checks the submitted evidence without GPU, training environment, videos or checkpoints.

The original pip snapshot is preserved as provenance. `requirements.txt` replaces its nonportable build-local packaging URL with the exported packaging26.4 version. CUDA-specific PyTorch wheels are installed from the official index first.
