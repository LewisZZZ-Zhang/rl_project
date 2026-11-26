#!/usr/bin/env bash
# Execute only the frozen, unfinished formal runs on one allocated 3080 Ti.
#SBATCH --account=sw5973
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:3080ti:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --job-name=rl-report-f01f02
#SBATCH --chdir=/scratch/tz2668/projects/RL/rl_project
#SBATCH --output=/scratch/tz2668/projects/RL/rl_project/outputs/report_formal_continuation_%j.log

set -euo pipefail
exec bash scripts/with_report_conda.sh python -u scripts/run_report_grid.py \
  --manifest configs/final_report/formal_grid.json
