"""Measure official LIBERO-40 instructions with the pinned SigLIP tokenizer."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
REVISION = '7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed'


def digest(path):
    """Hash an input artifact without loading or changing model weights."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_tasks(libero):
    """Read the pinned official map and language converter without simulator imports."""
    benchmark = libero / 'libero/libero/benchmark'
    tree = ast.parse((benchmark / 'libero_suite_task_map.py').read_text())
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'libero_task_map' for t in n.targets))
    mapping = ast.literal_eval(assignment.value)
    tree = ast.parse((benchmark / '__init__.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'grab_language_from_filename')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(benchmark / '__init__.py'), 'exec'), namespace)
    convert = namespace['grab_language_from_filename']
    for suite in SUITES:
        assert len(mapping[suite]) == 10
        for task in mapping[suite]:
            yield suite, task, convert(task + '.bddl')


def main():
    """Save every instruction, exact IDs, summary lengths and input provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--libero', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import transformers
    from transformers import AutoTokenizer
    import tokenizers
    import sentencepiece
    import google.protobuf
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, use_fast=False)
    assert type(tokenizer).__name__ == "SiglipTokenizer"
    manifest = json.loads((args.tokenizer / 'download_manifest.json').read_text())
    assert manifest['revision'] == REVISION
    for name, info in manifest['files'].items():
        assert digest(args.tokenizer / name) == info['sha256']
    rows = []
    for suite, task, instruction in official_tasks(args.libero):
        plain = tokenizer(instruction, add_special_tokens=False, padding=False, truncation=False)['input_ids']
        full = tokenizer(instruction, add_special_tokens=True, padding=False, truncation=False)['input_ids']
        rows.append(dict(suite=suite, task=task, instruction=instruction,
                         content_tokens=len(plain), input_tokens=len(full),
                         added_special_tokens=len(full)-len(plain), token_ids=full,
                         pieces=tokenizer.convert_ids_to_tokens(full)))
    assert len(rows) == 40 and not any(r['suite'] == 'libero_90' for r in rows)
    maximum = max(r['input_tokens'] for r in rows)
    lengths = [r['input_tokens'] for r in rows]
    groups = {}
    for suite in SUITES:
        group = [r for r in rows if r['suite'] == suite]
        values = [r['input_tokens'] for r in group]
        groups[suite] = dict(tasks=len(group), min=min(values), max=max(values),
                             mean=statistics.mean(values), median=statistics.median(values))
    padded = tokenizer([r['instruction'] for r in rows], add_special_tokens=True,
                       padding='max_length', max_length=64, truncation=False)
    assert all(len(ids) == 64 for ids in padded['input_ids'])
    for row, ids in zip(rows, padded['input_ids']):
        assert ids[:row['input_tokens']] == row['token_ids']
    result = dict(complete=True, scope='LIBERO-Spatial/Object/Goal/10; 40 suite entries; excludes LIBERO-90',
                  tasks=len(rows), unique_instructions=len({r['instruction'] for r in rows}),
                  model='google/siglip-base-patch16-224', revision=REVISION,
                  tokenizer_class=type(tokenizer).__name__, transformers_version=transformers.__version__,
                  tokenizers_version=tokenizers.__version__, sentencepiece_version=sentencepiece.__version__,
                  protobuf_version=google.protobuf.__version__, add_special_tokens=True,
                  padding=False, truncation=False, prompt_prefix='',
                  eos_token=tokenizer.eos_token, eos_token_id=tokenizer.eos_token_id,
                  pad_token=tokenizer.pad_token, pad_token_id=tokenizer.pad_token_id,
                  tokenizer_model_max_length=tokenizer.model_max_length,
                  minimum=min(lengths), maximum=maximum, mean=statistics.mean(lengths),
                  median=statistics.median(lengths), content_maximum=max(r['content_tokens'] for r in rows),
                  longest=[r for r in rows if r['input_tokens'] == maximum], suites=groups,
                  all_fit_64=True, all_fit_32=maximum <= 32,
                  libero_commit=subprocess.check_output(['git','-C',str(args.libero),'rev-parse','HEAD'],text=True).strip(),
                  task_map_sha256=digest(args.libero/'libero/libero/benchmark/libero_suite_task_map.py'),
                  language_converter_source_sha256=digest(args.libero/'libero/libero/benchmark/__init__.py'),
                  script_sha256=digest(Path(__file__)), tokenizer_assets=manifest['files'], instructions=rows)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (args.output/'instructions.csv').open('w',newline='') as stream:
        fields=['suite','task','instruction','content_tokens','input_tokens','added_special_tokens']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ['instructions','tokenizer_assets']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
