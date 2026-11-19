"""Download a pinned public SigLIP snapshot and record hashes outside Git."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'google/siglip-base-patch16-224'
FILES = ['config.json', 'preprocessor_config.json', 'model.safetensors', 'README.md']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/siglip/assets.json')
    parser.add_argument('--revision', help='Immutable revision for reproducing a previously frozen model')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Asset provenance already exists; verify it instead of resolving main again')
    info = HfApi(token=False).model_info(MODEL,revision=args.revision)
    revision = info.sha
    destination = ROOT / '.runtime/models/siglip-base-patch16-224' / revision
    print(json.dumps(dict(model=MODEL, revision=revision, destination=str(destination))), flush=True)
    start = time.time()
    snapshot_download(MODEL, revision=revision, allow_patterns=FILES,
                      local_dir=destination, token=False, max_workers=2)
    hashes = {}
    for name in FILES:
        path = destination / name
        hashes[name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    record = dict(model=MODEL, revision=revision, local_path=str(destination.relative_to(ROOT)),
                  files=hashes, downloaded_at=time.time(), download_seconds=time.time()-start,
                  versions={name:importlib.metadata.version(name) for name in
                            ['torch','torchvision','transformers','huggingface-hub','safetensors','tokenizers','numpy']})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)


if __name__ == '__main__':
    main()
