"""Reuse the read-only task copy already tracked in this project's Eric branch."""
from pathlib import Path
import sys
shared = Path(__file__).resolve().parents[2] / 'direct_action' / 'source'
if shared.is_dir() and str(shared) not in sys.path:
    sys.path.append(str(shared))
