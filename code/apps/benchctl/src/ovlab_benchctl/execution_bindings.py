"""OVLAB-owned placement configuration and the legacy SDK projection boundary."""
from collections.abc import Mapping
from ovlab_execution_sdk import Endpoint, RuntimeMount, RuntimeRequirements
from .errors import ConfigCompatibilityError, ConfigSchemaError


def execution_bindings(document):
    """Return canonical logical-role bindings, rejecting implicit fallback."""
    if not isinstance(document, dict) or set(document) - {'policy', 'benchmark'}:
        raise ConfigSchemaError('deployment.execution selects policy and benchmark roles only')
    output = {}
    for role, binding in document.items():
        if not isinstance(binding, dict) or set(binding) - {'engine', 'endpoint', 'artifact', 'sha256', 'executable', 'network'}:
            raise ConfigSchemaError(f'invalid execution binding for {role}')
        engine = binding.get('engine', 'docker')
        if engine not in {'docker', 'external', 'apptainer'}:
            raise ConfigSchemaError(f'unknown execution engine {engine!r}')
        if role == 'benchmark' and ('endpoint' in binding or engine == 'external'):
            raise ConfigCompatibilityError('a benchmark is a managed batch job and cannot use an external service endpoint')
        selected = dict(binding, engine=engine)
        if 'network' in binding and binding['network'] not in {'host','none'}:
            raise ConfigSchemaError('execution network must be host or none')
        endpoint = binding.get('endpoint')
        if role == 'policy' and engine == 'external' and endpoint is None:
            raise ConfigSchemaError(f'{engine} policy execution requires an explicit endpoint')
        if endpoint is not None:
            if not isinstance(endpoint, dict) or set(endpoint) - {'transport', 'host', 'port', 'path'}:
                raise ConfigSchemaError('invalid policy endpoint fields')
            try:
                value = Endpoint(**endpoint)
            except (TypeError, ValueError) as exc:
                raise ConfigSchemaError(f'invalid policy endpoint: {exc}') from exc
            if value.transport != 'tcp':
                raise ConfigCompatibilityError('cross-engine policy bindings require TCP')
            if value.host in {'0.0.0.0', '::'}:
                raise ConfigSchemaError('policy endpoint must be a connectable host, not a wildcard bind address')
            selected['endpoint'] = value.document()
        if engine == 'apptainer':
            from pathlib import Path
            from .execution_engines import ApptainerEngine
            if 'executable' in binding:
                try:
                    ApptainerEngine(binding['executable'])
                except (TypeError, ValueError) as exc:
                    raise ConfigSchemaError(str(exc)) from exc
            import re
            if bool(binding.get('artifact')) != bool(binding.get('sha256')):
                raise ConfigSchemaError('SIF artifact path and SHA must be selected together')
            if 'artifact' in binding and (not isinstance(binding.get('artifact'), str) or not Path(binding['artifact']).is_absolute()):
                raise ConfigSchemaError('Apptainer policy requires an absolute SIF artifact path')
            if 'sha256' in binding and (not isinstance(binding.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', binding['sha256'])):
                raise ConfigSchemaError('Apptainer policy requires its pinned SIF sha256')
        elif set(binding) & {'artifact', 'sha256', 'executable'}:
            raise ConfigSchemaError(f'{engine} binding cannot contain SIF artifact options')
        output[role] = selected
    return output


def evaluation_placement(configured, environment):
    """Select the same deployment backend for workflow planning and launch."""
    bindings = execution_bindings(configured.get("execution", {}))
    independent = (bindings.get("benchmark", {}).get("engine") == "apptainer"
                   or environment.get("OVLAB_EXECUTION_ARTIFACTS"))
    return bindings, configured.get("backend") or ("engines" if independent else "compose")


def policy_requirements(plugin, document, root, environment, mounts=()):
    """Plugins may supply neutral requirements; old manifests project once here."""
    from .policy_plugins import call_plugin
    from .plugin_mounts import validate_runtime_environment, validate_runtime_mounts
    custom = call_plugin(plugin, 'execution_requirements', document, root, environment)
    if custom is not None:
        if not isinstance(custom, RuntimeRequirements):
            raise ConfigCompatibilityError('policy execution_requirements must return RuntimeRequirements')
        validate_runtime_environment(custom.environment)
        validate_runtime_mounts([{'source': m.source, 'target': m.target, 'required_files': list(m.required_files)} for m in custom.mounts])
        from dataclasses import replace
        merged = {m.target: m for m in custom.mounts}
        for row in mounts:
            legacy = RuntimeMount(row['source'], row['target'], required_files=tuple(row.get('required_files', [])))
            if legacy.target in merged and merged[legacy.target] != legacy:
                raise ConfigCompatibilityError('policy runtime_mounts and execution_requirements disagree about a mount')
            merged[legacy.target] = legacy
        return replace(custom, mounts=tuple(merged.values()))
    return RuntimeRequirements(gpu=plugin.descriptor['deployment'].get('gpu', True),
        mounts=tuple(RuntimeMount(row['source'], row['target'], required_files=tuple(row.get('required_files', []))) for row in mounts))


def benchmark_requirements(owner, document, *, execution_profile, local_execution, devices, environment, deployment):
    from .benchmark_plugins import call_benchmark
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
