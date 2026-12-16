"""Typed benchmark discovery and control resolution without simulator imports."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
from pathlib import Path

from ovlab_benchmarks import BenchmarkPlugin
from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog, ProviderRef


def extension_catalog(root):
    from .policy_plugins import registry_path
    from .plugin_projects import read_document
    root = Path(root).resolve()
    frozen = root / 'configs/extensions/registry.json'
    path = frozen if (root / 'configs/.ovlab-bundle.json').is_file() and frozen.is_file() else registry_path(root)
    document = read_document(path)
    return ExtensionCatalog.from_runtime_registry(root, document)


@dataclass
class LoadedBenchmark:
    ref: ProviderRef
    descriptor: dict
    implementation: BenchmarkPlugin


def benchmark_for_reference(reference, root):
    catalog = extension_catalog(root)
    provider = catalog.resolve_provider(reference, expected_kind="benchmark")
    implementation = catalog.load_provider(reference, expected_kind="benchmark", contract=BenchmarkPlugin)
    return LoadedBenchmark(provider.ref, provider.descriptor, implementation)


def benchmark_for_document(document, root):
    reference = document.get('provider')
    if not isinstance(reference, str):
        raise ConfigSchemaError('benchmark configuration requires an explicit provider binding')
    catalog = extension_catalog(root)
    provider = catalog.resolve_provider(reference, expected_kind='benchmark')
    if provider.descriptor.get('config_type') != document.get('type'):
        raise ConfigCompatibilityError('benchmark type differs from its selected provider')
    implementation = catalog.load_provider(reference, expected_kind='benchmark', contract=BenchmarkPlugin)
    return LoadedBenchmark(provider.ref, provider.descriptor, implementation)


def call_benchmark(owner, method, *args, **kwargs):
    from ovlab_benchmarks import BenchmarkPluginCompatibilityError, BenchmarkPluginReferenceError, BenchmarkPluginValidationError
    try:
        return getattr(owner.implementation, method)(*args, **kwargs)
    except BenchmarkPluginValidationError as exc:
        raise ConfigSchemaError(str(exc)) from exc
    except BenchmarkPluginCompatibilityError as exc:
        raise ConfigCompatibilityError(str(exc)) from exc
    except BenchmarkPluginReferenceError as exc:
        raise ConfigReferenceError(str(exc)) from exc


def peer_context(owner, settings):
    from ovlab_core.contracts import BenchmarkContext
    plugin = owner.implementation
    catalog = call_benchmark(owner, 'task_catalog', settings)
    selection = call_benchmark(owner, 'select_tasks', settings, catalog)
    claims = plugin.method_claims(settings)
    identity = plugin.identity(settings)
    if identity.plugin_id != owner.ref.project:
        raise ConfigCompatibilityError('benchmark identity differs from its registered project')
    return BenchmarkContext(identity, plugin.describe_capabilities(settings), selection.identity, claims)


def create_adapter(owner, settings):
    from ovlab_benchmarks import BenchmarkAdapter, create_benchmark_adapter, validate_runtime_capabilities
    plugin = owner.implementation
    declared = plugin.describe_capabilities(settings)
    catalog = plugin.task_catalog(settings)
    selected = plugin.select_tasks(settings, catalog)
    delegate = create_benchmark_adapter(plugin, settings)

    class CheckedAdapter(BenchmarkAdapter):
        def _initialize(self, context):
            actual = delegate.initialize(context)
            validate_runtime_capabilities(declared, actual, plugin.capability_refinement(settings))
            return actual
        def _list_tasks(self):
            tasks = delegate.list_tasks()
            expected = {task.task_id: task for task in selected.tasks}
            actual = {task.task_id: task for task in tasks}
            if set(expected) != set(actual):
                raise ConfigCompatibilityError('runtime task catalog differs from its locked selection')
            for key, task in expected.items():
                observed = actual[key]
                if (task.task_name, task.natural_language_instruction, task.suite_name,
                    task.task_index, task.maximum_steps) != (
                    observed.task_name, observed.natural_language_instruction, observed.suite_name,
                    observed.task_index, observed.maximum_steps):
                    raise ConfigCompatibilityError(f'runtime task identity differs from catalog: {key}')
            return tasks
        def _reset_episode(self, context): return delegate.reset_episode(context)
        def _step(self, request): return delegate.step(request)
        def _abort_episode(self): return delegate.abort_episode()
        def _close(self): return delegate.close()
        def runtime_metadata(self):
            metadata = getattr(delegate, 'runtime_metadata', None)
            return metadata() if callable(metadata) else {}

        def rollout_identity(self):
            identity = getattr(delegate, 'rollout_identity', None)
            if callable(identity):
                return identity()
            return _runtime_identity(self.runtime_metadata())
    return CheckedAdapter()


def _runtime_identity(metadata):
    # The full renderer placement remains in the per-unit runtime evidence.
    renderer = metadata.get('renderer')
    if isinstance(renderer, dict) and 'device_id' in renderer:
        return {**metadata, 'renderer': {k: v for k, v in renderer.items()
                                         if k not in ('device_id', 'override_source')}}
    return metadata


@contextmanager
def worker_runtime(app, prepared, config, local_profile, device):
    """Project the leased GPU through the benchmark's own deployment hook."""
    if device is None:
        yield prepared
        return
    from ovlab_runner.canonical_readers import plain
    from .execution_bindings import benchmark_requirements
    from .strict_yaml import load

    resolved = prepared.resolved
    document = plain(resolved.scientific_config['components']['benchmark'])
    owner = benchmark_for_document(document, app.repository_root)
    execution = plain(resolved.execution_config)
    local = load(app._local_profile(local_profile))
    options = dict(execution_profile=execution.get('execution_profile', {}),
                   local_execution=local.get('execution', {}),
                   deployment=execution.get('deployment', {}).get('configured', {}))
    _, original = benchmark_requirements(owner, document, **options, devices=local['devices'],
                                         environment=app.environment)
    placement = call_benchmark(owner, 'worker_environment', resolved.benchmark_settings, device=device)
    if placement is None:
        # Older plugins derive placement from primary_gpu once their original
        # deployment variables are removed from the worker's inputs.
        inputs = {k: v for k, v in app.environment.items() if k not in original.environment}
    else:
        from .plugin_mounts import validate_runtime_environment
        placement = validate_runtime_environment(placement)
        if placement.keys() - original.environment.keys():
            raise ConfigCompatibilityError('worker placement may only override declared benchmark variables')
        inputs = {**app.environment, **original.environment, **placement}
    _, worker = benchmark_requirements(owner, document, **options, environment=inputs,
        devices={**local['devices'], 'primary_gpu': f'cuda:{device}'})
    if (set(worker.environment) != set(original.environment)
            or replace(worker, environment=original.environment) != original):
        raise ConfigCompatibilityError('GPU placement changed the benchmark deployment requirements')
    if placement is not None and not placement.items() <= worker.environment.items():
        raise ConfigCompatibilityError('benchmark deployment ignored the requested worker placement')
    overrides = {**worker.environment, 'CUDA_VISIBLE_DEVICES': device}
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        runtime = type(app)(app.repository_root, environment={**app.environment, **overrides})
        selected = runtime._resolved_experiment(config, local_profile=local_profile)
        actual = plain(selected.execution_config['benchmark']['runtime'])
        expected = execution['benchmark']['runtime']
        if (selected.scientific_config_hash != resolved.scientific_config_hash
                or _runtime_identity(actual) != _runtime_identity(expected)):
            raise ConfigCompatibilityError('GPU selection changed the benchmark identity')
        renderer = actual.get('renderer')
        if isinstance(renderer, dict) and renderer.get('device_id') is not None and str(renderer['device_id']) != device:
            raise ConfigCompatibilityError('renderer device conflicts with the leased worker GPU')
        yield replace(prepared, resolved=replace(resolved, benchmark_settings=selected.benchmark_settings))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
