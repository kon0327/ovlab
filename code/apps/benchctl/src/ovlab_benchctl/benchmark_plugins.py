"""Typed benchmark discovery and control resolution without simulator imports."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
from pathlib import Path

from ovlab_benchmarks import BenchmarkPlugin
from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog, ProviderRef


def extension_catalog(root):
    return ExtensionCatalog(root)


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
            return _runtime_identity(owner, self.runtime_metadata())
    return CheckedAdapter()


def _runtime_identity(owner, metadata):
    from ovlab_runner.canonical_readers import plain

    identity = call_benchmark(owner, 'runtime_identity', plain(metadata))
    if not isinstance(identity, dict):
        raise ConfigCompatibilityError('benchmark runtime_identity must return a mapping')
    return identity


def require_worker_placement(owner, *, worker_count, gpu):
    """Check declared support before starting GPU workers or policy services."""
    if not gpu:
        return
    plugin = owner.implementation
    if plugin.worker_placement_api is None:
        if worker_count > 1:
            raise ConfigCompatibilityError(
                f'{owner.ref} does not declare multi-worker GPU placement support')
        return
    if plugin.worker_placement_api != '1':
        raise ConfigCompatibilityError(f'{owner.ref} has an unsupported worker placement API')
    for name in ('worker_environment', 'validate_worker_placement'):
        method = getattr(type(plugin), name, None)
        if not callable(getattr(plugin, name, None)) or method is getattr(BenchmarkPlugin, name):
            raise ConfigCompatibilityError(f'{owner.ref} must implement {name} for worker placement')


def _static_worker_device(devices, device):
    """A benchmark without placement support may only keep its original GPU."""
    from ovlab_execution_sdk.contracts import gpu_device_list

    configured = devices.get('primary_gpu')
    try:
        primary, = gpu_device_list(configured.removeprefix('cuda:') if isinstance(configured, str) else '')
    except ValueError as exc:
        raise ConfigCompatibilityError('static benchmark requires one explicit primary GPU') from exc
    if primary.lower() != device.lower():
        raise ConfigCompatibilityError(
            'benchmark cannot remap its primary GPU without worker placement support')


def _deployment_options(app, execution, local_profile):
    from .strict_yaml import load

    local = load(app._local_profile(local_profile))
    return dict(execution_profile=execution.get('execution_profile', {}),
                local_execution=local.get('execution', {}),
                deployment=execution.get('deployment', {}).get('configured', {}),
                devices=local['devices'], environment=app.environment)


def worker_gpu_required(app, owner, resolved, local_profile):
    """Unassigned native workers must honor profile-specific GPU requirements."""
    from ovlab_runner.canonical_readers import plain

    plugin = type(owner.implementation)
    if (plugin.resolve_deployment is BenchmarkPlugin.resolve_deployment
            and plugin.execution_requirements is BenchmarkPlugin.execution_requirements):
        return owner.descriptor.get('deployment', {}).get('gpu', False)
    options = _deployment_options(app, plain(resolved.execution_config), local_profile)
    document = plain(resolved.scientific_config['components']['benchmark'])
    _, requirements = benchmark_requirements(owner, document, **options)
    return requirements.gpu


def _worker_environment(owner, document, settings, options, device):
    from .plugin_mounts import validate_runtime_environment

    if owner.implementation.worker_placement_api is None:
        _static_worker_device(options['devices'], device)
        return {}
    spec, original = benchmark_requirements(owner, document, **options)
    placement = validate_runtime_environment(call_benchmark(owner, 'worker_environment', settings, device=device))
    if placement.keys() - original.environment.keys():
        raise ConfigCompatibilityError('worker placement may only override declared benchmark variables')
    assigned = {**options,
                'environment': {**options['environment'], **original.environment, **placement},
                'devices': {**options['devices'], 'primary_gpu': f'cuda:{device}'}}
    selected, worker = benchmark_requirements(owner, document, **assigned)
    if ((spec.build_role, spec.image, spec.image_env) != (selected.build_role, selected.image, selected.image_env)
            or worker.environment != {**original.environment, **placement}
            or replace(worker, environment=original.environment) != original):
        raise ConfigCompatibilityError('GPU placement changed the benchmark deployment requirements')
    return worker.environment


@contextmanager
def worker_runtime(app, prepared, config, local_profile, device, *, worker_count=1):
    """Project the leased GPU through the benchmark's own deployment hook."""
    if device is None:
        yield prepared
        return
    from ovlab_runner.canonical_readers import digest, plain

    resolved = prepared.resolved
    document = plain(resolved.scientific_config['components']['benchmark'])
    owner = benchmark_for_document(document, app.repository_root)
    require_worker_placement(owner, worker_count=worker_count, gpu=True)
    execution = plain(resolved.execution_config)
    options = _deployment_options(app, execution, local_profile)
    variables = _worker_environment(owner, document, resolved.benchmark_settings, options, device)
    overrides = {**variables, 'CUDA_VISIBLE_DEVICES': device}
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        runtime = type(app)(app.repository_root, environment={**app.environment, **overrides})
        selected = runtime._resolved_experiment(config, local_profile=local_profile)
        actual = plain(selected.execution_config['benchmark']['runtime'])
        expected = execution['benchmark']['runtime']
        if (selected.scientific_config_hash != resolved.scientific_config_hash
                or digest(_runtime_identity(owner, actual)) != digest(_runtime_identity(owner, expected))):
            raise ConfigCompatibilityError('GPU selection changed the benchmark identity')
        if owner.implementation.worker_placement_api is not None:
            call_benchmark(owner, 'validate_worker_placement', selected.benchmark_settings, device=device)
        yield replace(prepared, resolved=replace(resolved, benchmark_settings=selected.benchmark_settings))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def benchmark_requirements(owner, document, *, execution_profile, local_execution, devices, environment, deployment):
    from ovlab_execution_sdk import RuntimeMount, RuntimeRequirements
    from .plugin_mounts import validate_runtime_environment, validate_runtime_mounts
    # The plugin describes needs without knowing OVLAB's selected engine.
    deployment = {key: value for key, value in deployment.items() if key not in {'execution','backend'}}
    custom = call_benchmark(owner, 'execution_requirements', document,
        execution_profile=execution_profile, local_execution=local_execution, devices=devices,
        environment=environment, deployment=deployment)
    if custom is None:
        runtime = call_benchmark(owner, 'resolve_deployment', document,
            execution_profile=execution_profile, local_execution=local_execution, devices=devices,
            environment=environment, deployment=deployment)
        custom = RuntimeRequirements(gpu=runtime.requires_gpu, environment=runtime.environment,
            mounts=tuple(RuntimeMount(m.source, m.target, m.read_only, m.required_files) for m in runtime.mounts))
    else:
        from ovlab_benchmarks import BenchmarkDeploymentSpec
        declared = owner.descriptor['deployment']
        runtime = BenchmarkDeploymentSpec(declared['role'], declared['image'], declared['image_env'])
    if not isinstance(custom, RuntimeRequirements):
        raise ConfigCompatibilityError('benchmark execution_requirements must return RuntimeRequirements')
    validate_runtime_environment(custom.environment)
    validate_runtime_mounts([{'source': m.source, 'target': m.target, 'required_files': list(m.required_files)} for m in custom.mounts], protect_tmp=False)
    return runtime, custom
