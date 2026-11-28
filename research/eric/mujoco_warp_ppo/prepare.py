"""Install only missing Warp components in an isolated cloud overlay and bootstrap."""
import os, sys, json, subprocess, time, traceback
from pathlib import Path

B = Path(os.environ['WARP_WORKSPACE'])
terminal = dict(status='running', started_at=time.time(), stage='warp_LIBERO_bootstrap')
try:
    subprocess.run([sys.executable, str(B/'source/export_scenes.py')], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                    '--target', str(B/'dependencies'), 'mujoco-warp', 'warp-lang', 'mujoco'], check=True)
    subprocess.run([sys.executable, str(B/'source/probe_warp.py')], check=True)
    terminal.update(status='completed', exit_code=0)
except Exception:
    terminal.update(status='failed', exit_code=1, error=traceback.format_exc())
finally:
    terminal['finished_at']=time.time()
    p=B/'output/bootstrap-terminal.tmp';p.write_text(json.dumps(terminal,indent=2))
    p.replace(B/'output/bootstrap-terminal.json')
sys.exit(terminal['exit_code'])
