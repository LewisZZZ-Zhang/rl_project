"""Remove only the three superseded Shanghai environments after clean-environment gates."""
import argparse,json,os,shutil,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--engineering',type=Path,required=True);a=p.parse_args()
root=Path('/scratch/tz2668/projects/RL/rl_project')
assert Path('/scratch/tz2668/migration/clean-conda-ready.txt').is_file()
assert json.loads((a.engineering/'paired_checks.json').read_text())['passed']
assert json.loads((a.engineering/'environment_parity.json').read_text())['passed']
for name in ['rl-ppo-shhpc','vfe-shhpc']:
 env=Path('/scratch/tz2668/envs')/name
 assert (env/'conda-meta/history').is_file() and not (env/'pyvenv.cfg').exists()
paths=[Path('/scratch/tz2668/envs/rl-ppo-5090'),root/'.runtime/envs/rl-siglip-5090',root/'.runtime/envs/vfe-recap-5090']
resolved=[str(p.resolve()) for p in paths]
# CPU/download jobs must be finished; do not remove a running interpreter.
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  if proc.stat().st_uid!=os.getuid():continue
  executable=str((proc/'exe').resolve(strict=True))
 except (OSError,RuntimeError):continue
 if any(executable.startswith(prefix+'/') for prefix in resolved):raise RuntimeError('Old environment still in use by pid '+proc.name)
removed=[]
for path in paths:
 assert path.is_dir() and not path.is_symlink(),path
 shutil.rmtree(path);removed.append(str(path))
archive=Path('/scratch/tz2668/migration/rl-ppo-5090.tar.gz')
if archive.exists():archive.unlink();removed.append(str(archive))
registry=Path.home()/'.conda/environments.txt'
if registry.exists():
 registry.write_text(''.join(line+'\n' for line in registry.read_text().splitlines() if str(Path(line).resolve()) not in resolved))
result=dict(complete=True,removed=removed,time=time.time(),reason='User requested fresh Conda installation and removal of copied environments',
            preserved=['models','datasets','checkpoints','experiment results','videos'])
(root/'environments/removed-migrated-envs.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
