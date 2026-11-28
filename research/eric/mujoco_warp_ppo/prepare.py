"""Install only missing Warp components in an isolated cloud overlay and bootstrap."""
import os, sys, json, subprocess, time, traceback
from pathlib import Path

B = Path(os.environ['WARP_WORKSPACE'])
terminal = dict(status='running', started_at=time.time(), stage='warp_LIBERO_bootstrap')
try:
    if not (B/'assets/scenes.json').exists():
        subprocess.run([sys.executable, str(B/'source/export_scenes.py')], check=True)
    # MuJoCo 4 splits the core bindings into a separate distribution.
    # Install overlapping mujoco namespace packages together; reuse pip cache.
    if not (B/'dependencies/mujoco/_version.py').exists():
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--upgrade',
                        '--target', str(B/'dependencies'),
                        'mujoco==4.0.1', 'mujoco-core==4.0.1'], check=True)
    if not (B/'dependencies/mujoco_warp').exists():
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps',
                        '--target', str(B/'dependencies'),
                        'mujoco-warp==4.0.1'], check=True)
    if not list((B/'dependencies').glob('warp_lang-1.19.0+cu12.dist-info')):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--upgrade',
                        '--target', str(B/'dependencies'),
                        'https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl'], check=True)
    subprocess.run([sys.executable, str(B/'source/probe_warp.py')], check=True)
    terminal.update(status='completed', exit_code=0)
except Exception:
    terminal.update(status='failed', exit_code=1, error=traceback.format_exc())
finally:
    terminal['finished_at']=time.time()
    name=os.environ.get('TERMINAL_NAME','bootstrap-terminal.json')
    p=B/'output'/(name+'.tmp');p.write_text(json.dumps(terminal,indent=2))
    p.replace(B/'output'/name)
sys.exit(terminal['exit_code'])
