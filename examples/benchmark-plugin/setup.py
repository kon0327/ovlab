"""Ship control code, defaults and build assets as an independent project."""
from pathlib import Path
from setuptools import setup

ROOT = Path(__file__).parent
assets = []
for path in ROOT.rglob('*'):
    relative = path.relative_to(ROOT)
    if path.is_file() and not any(part.startswith('.') or part in {'build', 'dist', '__pycache__'}
                                  or part.endswith('.egg-info') for part in relative.parts):
        if path.suffix not in {'.pyc', '.pyo'}:
            assets.append(path)
groups = {}
for path in sorted(assets):
    target = Path('share/ovlab/extensions/example-benchmark') / path.relative_to(ROOT).parent
    groups.setdefault(target.as_posix(), []).append(path.relative_to(ROOT).as_posix())
setup(data_files=list(groups.items()))
