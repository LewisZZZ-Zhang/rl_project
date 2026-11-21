"""Inventory presentation timing and Python docstrings without changing research artifacts."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    """Return the SHA256 of the actual artifact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    """Read current slide timings and all first-party Python class/function docstrings."""
    sources = {}
    definitions = []
    for root in ('src/rl_project', 'scripts'):
        for path in sorted((ROOT/root).rglob('*.py')):
            relative = str(path.relative_to(ROOT))
            sources[relative] = digest(path)
            tree = ast.parse(path.read_text(), filename=relative)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    definitions.append(dict(path=relative, line=node.lineno, name=node.name,
                                            kind=type(node).__name__, has_docstring=bool(ast.get_docstring(node))))
    slides = []
    html = (ROOT/'doc/SLIDES.html').read_text()
    for match in re.finditer(r'<section\b[^>]*id="(s\d+)"[^>]*>(.*?)</section>', html, re.S):
        body = match.group(2)
        heading = re.search(r'<h2[^>]*>(.*?)</h2>', body, re.S)
        timing = re.search(r'讲稿\s*·\s*(\d+)\s*秒', body)
        slides.append(dict(id=match.group(1), title=re.sub('<[^>]+>', '', heading.group(1)) if heading else '',
                           planned_seconds=int(timing.group(1)) if timing else None))
    assert slides and all(r['planned_seconds'] is not None for r in slides), 'Missing slide timing'
    missing = [r for r in definitions if not r['has_docstring']]
    return dict(project_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                source_sha256=sources, slides_sha256=digest(ROOT/'doc/SLIDES.html'), slides=slides,
                declared_presentation_seconds=sum(r['planned_seconds'] for r in slides),
                required_presentation_seconds=600, definitions=len(definitions),
                missing_docstrings=len(missing), affected_files=len({r['path'] for r in missing}),
                missing=missing, scope=['src/rl_project/**/*.py', 'scripts/**/*.py'],
                limitations=['Docstring presence is not a quality or completeness assessment.',
                             'Annotated talk duration is not measured rehearsal duration.',
                             'This inventory is not a certificate that all course requirements are satisfied.',
                             'Third-party code is excluded; active frozen dependencies are not modified.'])


def main():
    """Write a new immutable inventory JSON at the requested output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output path for a fresh inventory')
    result = inventory()
    result['audit_source_sha256'] = digest(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k:result[k] for k in ('definitions','missing_docstrings','affected_files','declared_presentation_seconds')}))


if __name__ == '__main__':
    main()
