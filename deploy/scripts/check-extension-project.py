#!/usr/bin/env python3
"""CPU wheel/asset/SDK gate for an independent extension or support library.

Run with the OVLAB host environment. Native runtimes and GPU execution are a
separate gate. All build output, registrations and acquired controls are private.
"""
from __future__ import annotations

import argparse
from email.parser import Parser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
for source in (*sorted((ROOT / 'code/packages').glob('*/src')),
               *sorted((ROOT / 'code/apps').glob('*/src'))):
    sys.path.insert(0, str(source))


def run(arguments, **kwargs):
    result = subprocess.run(arguments, text=True, capture_output=True, **kwargs)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def check(project, *, library_imports=(), companion_projects=()):
    project = Path(project).resolve()
    environment = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(prefix='ovlab-project-check-') as temporary:
        work = Path(temporary)
        copied = work / 'source'
        shutil.copytree(project, copied, ignore=shutil.ignore_patterns(
            '.git', '__pycache__', '*.egg-info', 'build', 'dist', '.venv', '.ovlab-env'))
        run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation',
             '--wheel-dir', str(work / 'wheels'), str(copied)], cwd=work, env=environment)
        wheel, = (work / 'wheels').glob('*.whl')
        with ZipFile(wheel) as archive:
            members = set(archive.namelist())
            metadata_name, = (name for name in members if name.endswith('.dist-info/METADATA'))
            metadata = Parser().parsestr(archive.read(metadata_name).decode())
            # Importable source must be in the actual wheel, not just its data
            # snapshot. This catches accidental namespace/package omissions.
            for source in (copied / 'src').rglob('*.py'):
                relative = source.relative_to(copied / 'src').as_posix()
                if '__pycache__' not in source.parts and relative not in members:
                    raise ValueError(f'wheel omits Python module: {relative}')
        installed = work / 'installed'
        run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-compile',
             '--target', str(installed), str(wheel)], cwd=work, env=environment)
        shutil.rmtree(copied)
        if library_imports:
            script = "import importlib, pathlib, sys; sys.path[:0] = sys.argv[2:]; "
            script += "modules = [importlib.import_module(n) for n in sys.argv[1].split(',')]; "
            script += "assert all(pathlib.Path(m.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[2])) for m in modules)"
            sdk_paths = [str(path) for path in (*sorted((ROOT / 'code/packages').glob('*/src')),
                                                *sorted((ROOT / 'code/apps').glob('*/src')))]
            run([sys.executable, '-I', '-c', script, ','.join(library_imports), str(installed), *sdk_paths],
                cwd=work, env=environment)
            result = {'category': 'library', 'imports': list(library_imports), 'runtime_tested': False}
        else:
            from ovlab_benchctl.extensions import ExtensionCatalog
            from ovlab_benchctl.extension_sources import prepare_projects
            from ovlab_benchctl.plugin_catalog import check_project
            from ovlab_benchctl.policy_plugins import registry_scope

            original = json.loads((project / 'extension.json').read_text())
            manifests = [path for path in (installed / 'share/ovlab').rglob('extension.json')
                         if json.loads(path.read_text()) == original]
            if len(manifests) != 1:
                raise ValueError('wheel must contain exactly one complete extension project under share/ovlab')
            packaged = manifests[0].parent
            if metadata['Version'] != original['version']:
                raise ValueError('wheel and manifest versions differ')
            host = work / 'host'
            shutil.copytree(ROOT / 'config', host / 'config')
            registry = host / 'registry.json'
            projects = {name: {'source': {'kind': 'local', 'path': str(ROOT / 'modules' / name)}}
                        for name in ('metrics-standard', 'reports-standard')}
            companions = []
            for path in companion_projects:
                path = Path(path).resolve()
                companion = json.loads((path / 'extension.json').read_text())['id']
                if companion in projects or companion == original['id']:
                    raise ValueError(f'conflicting companion project: {companion}')
                projects[companion] = {'source': {'kind': 'local', 'path': str(path)}}
                companions.append(companion)
            projects[original['id']] = {'source': {'kind': 'local', 'path': str(packaged)}}
            registry.write_text(json.dumps({'schema_version': 'ovlab.extensions/v1', 'projects': projects}))
            with registry_scope(host, {'OVLAB_EXTENSION_REGISTRY': str(registry)}):
                prepare_projects(host, [original['id'], *companions], controls=True)
                result = check_project(host, original['id'], category=original['category'])
                # Verify recipe and lock files are shipped, even for roles not
                # used by a particular configuration template.
                catalog = ExtensionCatalog(host, registry_path=registry)
                for recipe in catalog.project_manifest(original['id']).get('builds', {}).values():
                    for relative in (recipe['dockerfile'], *recipe.get('locks', [])):
                        if not (packaged / relative).is_file():
                            raise ValueError(f'wheel omits build asset: {relative}')
        return {'distribution': metadata['Name'], 'version': metadata['Version'],
                'wheel': wheel.name, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--library-import', action='append', default=[],
                        help='installed library control module to import; repeat for libraries without a manifest')
    parser.add_argument('--companion-project', type=Path, action='append', default=[],
                        help='explicit local project/fixture needed by cross-project configuration examples')
    args = parser.parse_args()
    if args.library_import and args.companion_project:
        parser.error('companion projects apply to extensions, not library import checks')
    print(json.dumps(check(args.project, library_imports=args.library_import,
                           companion_projects=args.companion_project), indent=2))


if __name__ == '__main__':
    main()
