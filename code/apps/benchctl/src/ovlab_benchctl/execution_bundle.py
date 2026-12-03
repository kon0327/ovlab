"""Portable, pinned controls and SIFs; datasets and checkpoints stay explicit binds."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

from .config_bundle import ConfigBundleBuilder
from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .evaluation_execution import EngineEvaluation
from .execution_artifacts import ExecutionArtifacts, canonical
from .execution_engines import _digest
from .policy_plugins import registry_scope
from .prepare_execution import prepare_execution_images

SCHEMA = 'ovlab.execution-bundle/v1'


def _files(root):
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ConfigReferenceError('execution bundle cannot contain symlinks')
        if path.is_file():
            rows.append({'path': path.relative_to(root).as_posix(), 'sha256': _digest(path), 'size': path.stat().st_size})
    return rows


def prepare_evaluation_bundle(repository_root, config, output, *, environment=None,
                              executable='apptainer', reuse=None, dry_run=False, compression='gzip'):
    """Prepare exact native/module images and the selected control-source closure."""
    environment = dict(os.environ if environment is None else environment)
    root = Path(output).expanduser().absolute()
    runtime = root / 'runtime'
    if (root.is_symlink() or runtime.exists() or runtime.is_symlink()
            or (root / 'execution-bundle.json').exists() or (root / 'execution-bundle.json').is_symlink()):
        raise ConfigReferenceError('choose an execution output without an existing runtime bundle')
    deployment = EngineEvaluation(repository_root, environment=environment)
    with registry_scope(repository_root, environment, offline=True):
        plan = deployment.plan(config, offline=True)
        if plan.backend != 'engines':
            raise ConfigCompatibilityError('portable preparation requires deployment.backend: engines')
        for role in ('policy', 'benchmark'):
            binding = plan.execution.get(role, {})
            if binding.get('engine', 'apptainer') not in {'apptainer', 'external'}:
                raise ConfigCompatibilityError('portable preparation requires Apptainer or an external endpoint')
            if 'artifact' in binding:
                raise ConfigCompatibilityError('portable preparation requires catalog-managed SIFs; remove absolute artifact/sha256 bindings or use the ordinary host evaluation command')
        if plan.execution.get('benchmark', {}).get('engine') == 'external':
            raise ConfigCompatibilityError('benchmark must be an owned batch job')
        deployment.run(plan, dry_run=True)
        builder = ConfigBundleBuilder(repository_root, environment=environment)
        bundle = builder.build(plan.experiment, plan.execution_profile,
            quantization=plan.quantization if plan.quantization_source == 'cli' else None,
            report_references=(plan.reporting_config,))
        if dry_run:
            return {'schema_version': SCHEMA, 'config': bundle.experiment, 'config_bundle': bundle.summary(),
                    'output': str(root), 'side_effects_performed': False}
        images = deployment._preflight_images(plan)
        metrics = deployment._prepare_metric_execution(plan, images, bundle=bundle)
        selection, report = deployment._prepare_report_execution(plan, images)
        references = list(images.values())
        references.extend(metrics[purpose]['image_id'] for purpose in ('evaluation', 'recompute'))
        references.append(report['report']['image_id'])
        prepared = prepare_execution_images(references, root, executable=executable, reuse=reuse, compression=compression)
        # The catalog and controls have independent pins. Publish the top-level
        # receipt only after every file is materialized and verified.
        with tempfile.TemporaryDirectory(prefix='.runtime-', dir=root) as temporary:
            stage = Path(temporary) / 'runtime'
            stage.mkdir()
            with builder.materialize(bundle) as controls:
                shutil.copytree(controls, stage / 'configs')
            lock = Path(repository_root) / 'deploy/docker/base-images.lock'
            (stage / 'deploy/docker').mkdir(parents=True)
            shutil.copyfile(lock, stage / 'deploy/docker/base-images.lock')
            if not plan.local_profile:
                raise ConfigReferenceError('portable preparation requires an explicit local profile for resource bindings')
            shutil.copyfile(plan.local_profile, stage / 'local.yaml')
            values = {}
            for variable, default, _ in deployment._profile_images(plan):
                values[variable] = deployment._environment_value(plan, variable) or default
            for key in ('OVLAB_DATA_ROOT', 'OVLAB_MODEL_DATA_ROOT', 'OVLAB_RUNS_ROOT', 'OVLAB_EXPORTS_ROOT',
                        'OVLAB_HOST_ARTIFACT_GID', 'OVLAB_GPU_DEVICE'):
                value = deployment._environment_value(plan, key)
                if value is not None:
                    values[key] = value
            for mount in deployment._runtime_mounts(plan):
                if mount.get('environment'):
                    values[mount['environment']] = mount['source']
            if any('\n' in value or '\r' in value for value in values.values()):
                raise ConfigSchemaError('portable runtime environment cannot contain newlines')
            (stage / 'deploy/compose').mkdir()
            (stage / 'deploy/compose/runtime.env').write_text(''.join(f'{key}={value}\n' for key, value in values.items()))
            # Module artifacts are small frozen source/config packets, not weights.
            from .module_execution import module_store_root
            store = module_store_root(repository_root, environment=environment,
                                      runs_root=deployment._bind_source(plan, 'OVLAB_RUNS_ROOT'))
            for row in (metrics['evaluation'], metrics['recompute'], report['report']):
                destination = stage / 'module-artifacts' / row['artifact_id']
                destination.parent.mkdir(exist_ok=True)
                shutil.copytree(store / 'artifacts' / row['artifact_id'], destination)
            document = {'schema_version': SCHEMA, 'config': bundle.experiment,
                        'catalog_sha256': prepared['sha256'], 'environment': values,
                        'files': _files(stage)}
            stage.rename(runtime)
        payload = canonical(document) + b'\n'
        manifest = root / 'execution-bundle.json'
        if manifest.exists() or manifest.is_symlink():
            raise ConfigReferenceError('execution bundle receipt already exists')
        with manifest.open('xb') as stream:
            stream.write(payload)
        manifest.chmod(0o444)
        return {'schema_version': SCHEMA, 'bundle': str(root), 'sha256': hashlib.sha256(payload).hexdigest(),
                'catalog': prepared, 'config': bundle.experiment, 'side_effects_performed': True}


def _load_bundle(root, sha256):
    path = root / 'execution-bundle.json'
    if path.is_symlink() or not path.is_file():
        raise ConfigReferenceError('execution bundle receipt must be a regular file')
    if not isinstance(sha256, str) or _digest(path) != sha256:
        raise ConfigCompatibilityError('execution bundle differs from its pinned SHA-256')
    try:
        document = json.loads(path.read_text())
    except ValueError as exc:
        raise ConfigSchemaError('invalid execution bundle JSON') from exc
    if (not isinstance(document, dict)
            or set(document) != {'schema_version', 'config', 'catalog_sha256', 'environment', 'files'}
            or document['schema_version'] != SCHEMA or not isinstance(document['config'], str)
            or not isinstance(document['environment'], dict) or not isinstance(document['files'], list)
            or any(not isinstance(key,str) or not key.startswith('OVLAB_') or not isinstance(value,str)
                   for key,value in document['environment'].items())):
        raise ConfigSchemaError('invalid execution bundle fields')
    seen = set()
    for row in document['files']:
        if (not isinstance(row, dict) or set(row) != {'path', 'size', 'sha256'}
                or not isinstance(row['path'], str) or not row['path']
                or PurePosixPath(row['path']).is_absolute() or '..' in PurePosixPath(row['path']).parts
                or '\\' in row['path'] or row['path'] in seen):
            raise ConfigSchemaError('invalid execution bundle file path')
        seen.add(row['path'])
        path = root / 'runtime' / row['path']
        current = root / 'runtime'
        for part in PurePosixPath(row['path']).parts:
            current /= part
            if current.is_symlink():
                raise ConfigReferenceError('execution bundle file cannot contain symlinks')
        if not path.is_file() or path.stat().st_size != row['size'] or _digest(path) != row['sha256']:
            raise ConfigCompatibilityError(f'execution bundle file changed or is missing: {row["path"]}')
    # Config is a frozen relative reference, never a path outside the packet.
    if not ('configs/' + document['config']) in seen:
        raise ConfigReferenceError('execution configuration is absent from the pinned bundle')
    ExecutionArtifacts(root / 'execution-artifacts.json', document['catalog_sha256'])
    return document


def execute_evaluation_bundle(output, sha256, *, environment=None, local_profile=None,
                              data_root=None, runs_root=None, exports_root=None, dry_run=False):
    """Relocate prepared controls and bind caller-owned resources; never build/pull."""
    root = Path(output).expanduser().resolve()
    document = _load_bundle(root, sha256)
    runtime = root / 'runtime'
    if runtime.is_symlink():
        raise ConfigReferenceError('execution runtime cannot be a symlink')
    environment = dict(os.environ if environment is None else environment)
    # Prepared controls own these selectors; inherited authoring profiles cannot
    # redirect a pinned packet to an unrelated project or artifact catalog.
    for key in ('OVLAB_PLUGIN_REGISTRY', 'OVLAB_EXECUTION_PROFILE', 'OVLAB_REPORT_SELECTION',
                'OVLAB_REPORT_EXECUTION', 'OVLAB_MODULE_STORE'):
        environment.pop(key, None)
    environment.update(document['environment'])
    environment.update(OVLAB_ROOT=str(runtime),
        OVLAB_EXTENSION_REGISTRY=str(runtime / 'configs/extensions/registry.json'),
        OVLAB_LOCAL_PROFILE=str(Path(local_profile).expanduser().resolve() if local_profile else runtime / 'local.yaml'),
        OVLAB_COMPOSE_ENV_FILE=str(runtime / 'deploy/compose/runtime.env'),
        OVLAB_EXECUTION_ARTIFACTS=str(root / 'execution-artifacts.json'),
        OVLAB_EXECUTION_ARTIFACTS_SHA256=document['catalog_sha256'])
    for key, value in (('OVLAB_DATA_ROOT', data_root), ('OVLAB_MODEL_DATA_ROOT', data_root),
                       ('OVLAB_RUNS_ROOT', runs_root), ('OVLAB_EXPORTS_ROOT', exports_root)):
        if value is not None:
            environment[key] = str(Path(value).expanduser().resolve())
    deployment = EngineEvaluation(runtime, environment=environment)
    with registry_scope(runtime, environment, offline=True):
        plan = deployment.plan('configs/' + document['config'], offline=True)
        # Check all SIFs before creating output/cache directories or loading models.
        artifacts = ExecutionArtifacts(root / 'execution-artifacts.json', document['catalog_sha256'])
        if not dry_run:
            for identifier in artifacts.document['images']:
                artifacts.inspect(identifier)
            from .module_execution import module_store_root
            store = module_store_root(runtime, environment=environment,
                                      runs_root=deployment._bind_source(plan, 'OVLAB_RUNS_ROOT'))
            from .module_artifacts import verify_module_artifact
            for source in sorted((runtime / 'module-artifacts').iterdir()):
                original = verify_module_artifact(source)
                target = store / 'artifacts' / source.name
                if target.exists():
                    if verify_module_artifact(target).sha256 != original.sha256:
                        raise ConfigCompatibilityError('runtime module cache conflicts with the prepared artifact')
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(source, target)
        return deployment.run(replace(plan, backend='engines'), dry_run=dry_run)
