"""Bridge selected module controls to neutral preflight and runtime registries."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from types import SimpleNamespace

from .errors import ConfigCompatibilityError
from .extensions import ExtensionCatalog
from .metric_selection import definition_document
from .module_catalog import load_module
from .registry import registry_path

_IMAGE_METADATA = Path("/usr/share/ovlab/module-image.json")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def declaration_registry(selection):
    """Adapt SDK metadata without invoking any numerical implementation factory."""
    from ovlab_core.contracts import SignalAccess
    import numpy as np
    from ovlab_metrics import (
        MetricDescriptor, MetricLevel, MetricRegistry, MetricRequirements, MetricScope,
        MinimumSampleRequirement, OptimizationDirection, SignalRequirement, TraceField,
        TraceFieldRequirement,
    )
    plugins = []
    for definition in selection.definitions.values():
        for signal in definition.signals:
            try:
                np.dtype(signal.dtype)
            except (TypeError, ValueError) as exc:
                raise ConfigCompatibilityError(
                    f"metric {definition.metric_id} declares an invalid signal dtype {signal.dtype!r}"
                ) from exc
        descriptor = MetricDescriptor(definition.metric_id, definition.display_name,
            definition.description, definition.method_version, MetricLevel(definition.metric_level),
            definition.is_failure_indicator, definition.unit,
            OptimizationDirection(definition.optimization_direction),
            tuple(MetricScope(scope) for scope in definition.scopes))
        requirements = MetricRequirements(
            fields=tuple(TraceFieldRequirement(TraceField(item.field), item.required)
                         for item in definition.trace_fields),
            signals=tuple(SignalRequirement(item.name, item.dtype, item.shape,
                tuple(SignalAccess(access) for access in item.allowed_access), item.required)
                for item in definition.signals),
            minimum_samples=tuple(MinimumSampleRequirement(TraceField(item.field), item.minimum_samples)
                                  for item in definition.trace_fields if item.minimum_samples),
        )
        plugins.append(SimpleNamespace(descriptor=descriptor, requirements=requirements))
    registry = MetricRegistry(plugins, dependencies={key: value.dependencies
        for key, value in selection.definitions.items()})
    registry.ordered_ids(selection.enabled_metric_ids)
    return registry


def _verify_image(artifact, execution, purpose, module_hash):
    from .module_execution import validate_metric_execution
    checked = validate_metric_execution(execution)
    if checked["module_hash"] != module_hash:
        raise ConfigCompatibilityError("metric execution differs from its scientific module selection")
    if artifact.purpose != purpose or artifact.artifact_id != checked[purpose]["artifact_id"]:
        raise ConfigCompatibilityError("metric worker artifact differs from the recorded execution identity")
    try:
        image = json.loads(_IMAGE_METADATA.read_text())
        row = checked[purpose]
        expected = {"artifact_id": row["artifact_id"], "artifact_sha256": row["artifact_sha256"],
                    "base_image_id": row["base_image_id"], "build_sha256": row["build_sha256"],
                    "purpose": purpose}
        if not isinstance(image, dict) or any(image.get(key) != value for key, value in expected.items()):
            raise ValueError("worker image differs from its recorded build")
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigCompatibilityError("metric worker image provenance differs from its recorded execution identity") from exc


def _selected_catalog(selection, root, environment, *, purpose, execution=None):
    artifact_path = environment.get("OVLAB_MODULE_ARTIFACT_ROOT")
    if artifact_path:
        from .module_artifacts import artifact_catalog, verify_module_artifact
        artifact = verify_module_artifact(artifact_path)
        if execution is None:
            raise ConfigCompatibilityError("frozen metric execution requires its exact recorded image/artifact identity")
        _verify_image(artifact, execution, purpose, selection.module_hash)
        if (_canonical(artifact.manifest["lock"]) != _canonical(selection.selected_lock)
                or _canonical(artifact.manifest["configs"]) != _canonical(selection.normalized_config_documents())):
            raise ConfigCompatibilityError("metric artifact code/config closure differs from its selected scientific lock")
        return artifact_catalog(artifact)
    if execution is not None or purpose == "recompute" or (Path(root) / "configs/.ovlab-bundle.json").is_file():
        raise ConfigCompatibilityError("frozen metric execution requires its exact composed module artifact")
    catalog = ExtensionCatalog(root, registry_path=registry_path(root))
    from .metric_selection import selected_metric_lock
    if _canonical(selected_metric_lock(catalog, selection.providers.values())) != _canonical(selection.selected_lock):
        raise ConfigCompatibilityError("metric source identity changed after configuration resolution")
    return catalog


def runtime_registry(selection, repository_root, *, environment, purpose="evaluation", execution=None):
    """Create only selected implementations after verifying their frozen identity."""
    from ovlab_metrics import MetricRegistry, canonical_config
    from ovlab_metrics.plugin import EpisodeMetricPlugin
    from ovlab_metric_sdk.runtime import MetricRuntime
    catalog = _selected_catalog(selection, repository_root, environment,
                                purpose=purpose, execution=execution)
    plugins, configurations = [], {}
    for metric_id in selection.enabled_metric_ids:
        implementation = load_module(catalog, selection.providers[metric_id], expected_kind="metric")
        definition = implementation.describe()
        if definition_document(definition) != definition_document(selection.definitions[metric_id]):
            raise ConfigCompatibilityError(f"metric {metric_id} runtime control differs from its recorded declaration")
        runtime = implementation.create_runtime(_plain(selection.configurations[metric_id]))
        if not isinstance(runtime, MetricRuntime):
            raise ConfigCompatibilityError(f"metric {metric_id} factory must return MetricRuntime")
        runtime.validate_definition(definition)
        if (definition.dependencies and isinstance(runtime.plugin, EpisodeMetricPlugin)
                and type(runtime.plugin).evaluate_with_results is EpisodeMetricPlugin.evaluate_with_results):
            raise ConfigCompatibilityError(f"metric {metric_id} must implement dependency-aware episode evaluation")
        if _canonical(canonical_config(runtime.config)) != _canonical(selection.configurations[metric_id]):
            raise ConfigCompatibilityError(f"metric {metric_id} factory changed its normalized scientific config")
        plugins.append(runtime.plugin)
        configurations[metric_id] = runtime.config
    registry = MetricRegistry(plugins, dependencies={key: value.dependencies
        for key, value in selection.definitions.items()})
    registry.ordered_ids(selection.enabled_metric_ids)
    return registry, configurations


def episode_evaluator(reference, repository_root, *, catalog, environment):
    """Bind the selected local metric runtimes once for repeated exploratory episodes."""
    from ovlab_metrics import MetricEvaluator
    from .metric_selection import resolve_metric_selection
    from .strict_yaml import load

    selection = resolve_metric_selection(load(catalog.config_path(reference)), repository_root, catalog=catalog)
    registry, settings = runtime_registry(selection, repository_root, environment=environment)
    evaluator = MetricEvaluator(registry)
    return lambda trace: evaluator.evaluate(trace, settings)


def recorded_selection(plan, repository_root, *, environment):
    """Recreate exact locked controls from a recompute worker, never host discovery."""
    from .metric_settings import MetricSetSettings
    from .module_artifacts import artifact_catalog, verify_module_artifact
    metadata = plan.get("metadata", {})
    bindings = metadata.get("metric_bindings")
    lock = metadata.get("metric_lock")
    if not isinstance(bindings, dict) or not isinstance(lock, dict):
        raise ConfigCompatibilityError("this run has no locked metric providers; exact module recomputation is unavailable")
    path = environment.get("OVLAB_MODULE_ARTIFACT_ROOT")
    if not path:
        raise ConfigCompatibilityError("metric replay requires the recorded isolated recompute image")
    artifact = verify_module_artifact(path)
    from .module_execution import validate_metric_execution
    execution = validate_metric_execution(metadata.get("metric_execution"))
    if artifact.purpose != "recompute" or artifact.artifact_id != execution["recompute"]["artifact_id"]:
        raise ConfigCompatibilityError("metric replay worker does not contain the recorded artifact")
    expected_configs = {item["provider"]: {"schema_version": "0.1.0", "kind": "metric",
        "provider": item["provider"], "settings": item["settings"]} for item in bindings.values()}
    if (_canonical(artifact.manifest["lock"]) != _canonical(lock)
            or _canonical(artifact.manifest["configs"]) != _canonical(expected_configs)):
        raise ConfigCompatibilityError("metric replay artifact differs from the canonical source/config lock")
    _verify_image(artifact, execution, "recompute", metadata.get("metric_module_hash"))
    catalog = artifact_catalog(artifact)
    definitions, providers, configurations = {}, {}, {}
    for metric_id in plan["enabled_metric_ids"]:
        binding = bindings[metric_id]
        implementation = load_module(catalog, binding["provider"], expected_kind="metric")
        definition = implementation.describe()
        if definition.metric_id != metric_id or definition_document(definition) != binding["definition"]:
            raise ConfigCompatibilityError(f"metric replay declaration differs for {metric_id}")
        definitions[metric_id] = definition
        providers[metric_id] = binding["provider"]
        configurations[metric_id] = binding["settings"]
    selection = MetricSetSettings(tuple(plan["enabled_metric_ids"]), tuple(plan["required_metric_ids"]),
                                  configurations, providers, definitions, lock)
    if selection.module_hash != metadata.get("metric_module_hash"):
        raise ConfigCompatibilityError("metric replay scientific selection identity differs from the canonical plan")
    if _canonical(plan["metric_configurations"]) != _canonical(selection.configurations):
        raise ConfigCompatibilityError("metric replay configuration differs from its recorded binding")
    _selected_catalog(selection, repository_root, environment, purpose="recompute",
                      execution=metadata.get("metric_execution"))
    return selection
