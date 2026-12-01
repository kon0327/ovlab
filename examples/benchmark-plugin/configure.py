#!/usr/bin/env python3
"""Prepare a private CPU evaluation configuration without changing root registration."""
import argparse
import json
import os
import shlex
from pathlib import Path
import tempfile


def configure(root, *, data_root=None, policy_project=None, benchmark_project=None, dry_run=False):
    root = Path(root).resolve()
    package = Path(benchmark_project or root / 'examples/benchmark-plugin').expanduser().resolve()
    policy = Path(policy_project or root / 'examples/policy-plugin').expanduser().resolve()
    checkpoint = policy / 'fixtures/checkpoint'
    if not checkpoint.is_dir():
        raise ValueError(f'example checkpoint is missing: {checkpoint}')
    data = Path(data_root or Path(tempfile.gettempdir()) / 'ovlab-cpu-plugin-demo').expanduser().resolve()
    registry = json.loads((Path(__file__).parent / 'registry.json').read_text())
    for name, project in (('example-policy', policy), ('example-benchmark', package)):
        manifest = json.loads((project / 'extension.json').read_text())
        if manifest.get('id') != name or manifest.get('category') != 'plugin':
            raise ValueError(f'expected independent plugin {name}: {project}')
        registry['projects'][name]['source']['path'] = str(project)
    profile = f'''schema_version: "0.1.0"
kind: local_profile
id: cpu-plugin-example-local
paths:
  checkpoint_root: {json.dumps(str(data / 'checkpoints'))}
  dataset_root: {json.dumps(str(data / 'datasets'))}
  runs_root: {json.dumps(str(data / 'runs'))}
devices:
  primary_gpu: cpu
resources:
  checkpoints:
    example-constant:
      local_path: {json.dumps(str(checkpoint))}
'''
    compose_values = {
        'OVLAB_RUNS_ROOT': str(data / 'runs'),
        'OVLAB_EXPORTS_ROOT': str(data / 'exports'),
        'OVLAB_CONFIGS_ROOT': str(root / 'configs'),
        'OVLAB_HOST_ARTIFACT_GID': str(os.getgid()),
        'OVLAB_REPORTING_IMAGE': 'ovlab-reporting:local',
    }
    env = ''.join(f'{key}={json.dumps(value.replace("$", "$$"))}\n' for key, value in compose_values.items())
    host_values = {
        'OVLAB_DATA_ROOT': str(data), 'OVLAB_MODEL_DATA_ROOT': str(data),
        'OVLAB_RUNS_ROOT': str(data / 'runs'), 'OVLAB_EXPORTS_ROOT': str(data / 'exports'),
        'OVLAB_EXTENSION_REGISTRY': str(root / 'configs/extensions/cpu-example.json'),
        'OVLAB_LOCAL_PROFILE': str(root / 'configs/local/cpu-plugin-example.yaml'),
        'OVLAB_COMPOSE_ENV_FILE': str(root / 'configs/local/cpu-plugin-example.env'),
    }
    shell = '# Source this file in bash before build, evaluation and replay.\n'
    shell += ''.join(f'export {key}={shlex.quote(value)}\n' for key, value in host_values.items())
    shell += 'unset OVLAB_EXECUTION_PROFILE OVLAB_PLUGIN_REGISTRY\n'
    files = {
        root / 'configs/extensions/cpu-example.json': json.dumps(registry, indent=2) + '\n',
        root / 'configs/evaluation/cpu-plugin-example.yaml': 'schema_version: "0.1.0"\nkind: experiment\nextends: plugin://example-benchmark/evaluate.yaml\n',
        root / 'configs/local/cpu-plugin-example.yaml': profile,
        root / 'configs/local/cpu-plugin-example.env': env,
        root / 'configs/local/cpu-plugin-example.sh': shell,
    }
    for target, content in files.items():
        if not target.resolve().is_relative_to(root):
            raise ValueError(f'example configuration escapes the repository: {target}')
        if target.exists() and (not target.is_file() or target.read_text() != content):
            raise ValueError(f'preserving modified configuration: {target}')
    if not dry_run:
        for target, content in files.items():
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('x') as stream:
                    stream.write(content)
    return [str(path.relative_to(root)) for path in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--policy-project', type=Path, help='independent CPU policy example project')
    parser.add_argument('--benchmark-project', type=Path, help='independent CPU benchmark example project')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for path in configure(args.root, data_root=args.data_root, policy_project=args.policy_project,
                          benchmark_project=args.benchmark_project, dry_run=args.dry_run):
        print(path)


if __name__ == '__main__':
    main()
