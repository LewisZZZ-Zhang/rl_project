"""Resolve the pinned LIBERO submodule and private runtime configuration."""
import os
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
LIBERO_COMMIT = 'f78abd68ee283de9f9be3c8f7e2a9ad60246e95c'
TASKS = {'close': 'KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet',
         'open': 'KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet'}


def configure_libero():
    """Configure this checkout without modifying another project's runtime paths."""
    source = ROOT / 'third_party/LIBERO'
    benchmark = source / 'libero/libero'
    if not benchmark.is_dir():
        raise FileNotFoundError('Initialize third_party/LIBERO first')
    sys.path.insert(0, str(source)) if str(source) not in sys.path else None
    folder = ROOT / '.runtime/libero'
    folder.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump({'benchmark_root': str(benchmark), 'bddl_files': str(benchmark/'bddl_files'),
        'init_states': str(benchmark/'init_files'), 'assets': str(benchmark/'assets'),
        'datasets': str(ROOT/'data')})
    target = folder/'config.yaml'
    if not target.exists() or target.read_text() != content:
        tmp = folder/f'config.{os.getpid()}.tmp'
        tmp.write_text(content)
        tmp.replace(target)
    os.environ['LIBERO_CONFIG_PATH'] = str(folder)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT/'.runtime/numba'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.runtime/matplotlib'))
    return benchmark
