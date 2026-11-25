#!/usr/bin/env bash
#SBATCH --job-name=rl-fresh-conda
#SBATCH --account=sw5973
#SBATCH --partition=debug
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/tz2668/migration/fresh-conda-create-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
for name in rl-ppo-shhpc vfe-shhpc; do
 /scratch/tz2668/miniconda3/bin/conda create -y --offline --override-channels -c conda-forge -n "$name" python=3.10 pip 'setuptools>=68,<81' wheel
done
date -Is > /scratch/tz2668/migration/fresh-conda-created.txt
