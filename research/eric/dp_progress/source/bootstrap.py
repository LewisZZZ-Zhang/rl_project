from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
for folder in [root/'direct_action/source',Path(__file__).resolve().parents[1]/'upstream/src']:
 if folder.is_dir() and str(folder) not in sys.path:sys.path.append(str(folder))
