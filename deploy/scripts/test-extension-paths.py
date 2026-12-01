"""Print cached, explicitly registered integration source roots for pytest."""
from pathlib import Path
import os
import sys

from ovlab_benchctl.extensions import ExtensionCatalog

root = Path(__file__).resolve().parents[2]
catalog = ExtensionCatalog(root, registry_path=os.environ.get('OVLAB_EXTENSION_REGISTRY', root / 'plugins/registry.json'))
paths = []
for project in catalog.document['projects']:
    manifest = catalog.project_manifest(project)
    roots = [catalog.project_root(project)]
    roots.extend(catalog.source_root(f'{project}/{source}')
                 for source in dict.fromkeys(source for provider in manifest['providers'].values()
                                             for source in provider.get('control_sources', [])))
    for directory in roots:
        source = directory / 'src' if (directory / 'src').is_dir() else directory
        if str(source) not in paths:
            paths.append(str(source))
print(os.pathsep.join(paths))
