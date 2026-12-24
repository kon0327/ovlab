"""Resolve integration test inputs through the selected project catalog.

Tests may mutate private local copies; managed Git caches remain immutable.
No test helper fetches from the network. Prepare controls explicitly first.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import os
import shutil
import tempfile

from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.registry import registry_path

ROOT = Path(__file__).resolve().parents[3]
_WORKSPACE = tempfile.TemporaryDirectory(prefix="ovlab-test-projects-")


def catalog():
    return ExtensionCatalog(ROOT, environment=os.environ, offline=True)


def project_root(name):
    return catalog().project_root(name)


@lru_cache(maxsize=1)
def _local_registry(path):
    selected = ExtensionCatalog(ROOT, registry_path=path, offline=True)
    document = selected.document
    workspace = Path(tempfile.mkdtemp(dir=_WORKSPACE.name))
    for name, registration in document["projects"].items():
        source = selected.project_root(name)
        target = workspace / name
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(
            '.git', '__pycache__', '*.egg-info', 'build', 'dist', '.pytest_cache'))
        manifest_path = target / registration.get('manifest', 'extension.json')
        manifest = json.loads(manifest_path.read_text())
        for source_name, selection in manifest.get('sources', {}).items():
            # Resolve local paths against the original project before relocation.
            # Runtime Git inputs keep their pins. Controls use the verified checkout.
            control = any(source_name in provider.get('control_sources', []) for provider in manifest['providers'].values())
            if selection['kind'] == 'local' or control:
                manifest['sources'][source_name] = {
                    'kind': 'local', 'path': str(selected.source_root(f'{name}/{source_name}'))}
        manifest_path.write_text(json.dumps(manifest))
        registration['source'] = {'kind': 'local', 'path': str(target)}
    for selection in document.get('infrastructure', {}).get('sources', {}).values():
        if selection['kind'] == 'local':
            path = Path(selection['path'])
            selection['path'] = str(path if path.is_absolute() else ROOT / path)
    return document


def local_registry():
    return deepcopy(_local_registry(registry_path(ROOT, environment=os.environ)))


def copy_projects(root):
    """Materialize editable project fixtures for tests that alter defaults."""
    root = Path(root)
    document = local_registry()
    (root / 'plugins').mkdir(parents=True, exist_ok=True)
    for name, registration in document['projects'].items():
        target = root / 'plugins' / name
        shutil.copytree(registration['source']['path'], target)
        registration['source']['path'] = str(target)
    (root / 'plugins/registry.json').write_text(json.dumps(document))
