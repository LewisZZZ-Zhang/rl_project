#!/usr/bin/env bash
#SBATCH --job-name=rl-fresh-packages
#SBATCH --account=sw5973
#SBATCH --partition=debug
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/tz2668/migration/fresh-conda-packages-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
project=/scratch/tz2668/projects/RL/rl_project
cd "$project"
/usr/bin/python3 - <<'PY'
from pathlib import Path
import hashlib,re
root=Path('environments')
for name in ['rl-ppo-shhpc','vfe-shhpc']:
 lines=[]
 for line in (root/(name+'.txt')).read_text().splitlines():
  if line.startswith(('torch @','torchvision @')):
   package=line.split()[0];version='2.7.1+cu128' if package=='torch' else '0.22.1+cu128'
   wheel=next(Path('/scratch/tz2668/wheelhouse').glob(package+'-'+version+'-*.whl'))
   assert hashlib.sha256(wheel.read_bytes()).hexdigest()==line.split('sha256=')[1]
   line=package+'=='+version
  lines.append(line)
 Path('/scratch/tz2668/migration',name+'-offline.txt').write_text('\n'.join(lines)+'\n')
PY
for name in rl-ppo-shhpc vfe-shhpc; do
 py=/scratch/tz2668/envs/$name/bin/python
 "$py" -m pip install --no-index --no-build-isolation --find-links /scratch/tz2668/wheelhouse -r "/scratch/tz2668/migration/$name-offline.txt"
 "$py" -m pip install --no-index --no-build-isolation --no-deps -e .
 if [[ $name == rl-ppo-shhpc ]]; then "$py" -m pip install --no-index --no-build-isolation --no-deps -e third_party/LIBERO; fi
 "$py" -m pip check
 "$py" -m pip freeze > "environments/$name.lock.txt"
 /scratch/tz2668/miniconda3/bin/conda list -p "/scratch/tz2668/envs/$name" --explicit > "environments/$name.conda-explicit.txt"
 "$py" -c 'import sys,torch,transformers,numpy; print(sys.executable,sys.prefix,sys.base_prefix,torch.__version__,transformers.__version__,numpy.__version__); assert sys.prefix == sys.base_prefix'
done
date -Is > /scratch/tz2668/migration/clean-conda-ready.txt
