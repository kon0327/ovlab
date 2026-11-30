"""Explicit metric module control selection, independent of native runtimes."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, is_dataclass

from .errors import ConfigCompatibilityError
from .extensions import ExtensionCatalog
from .metric_settings import MetricSetSettings
from .module_catalog import load_module, load_module_config
from .policy_plugins import registry_path
from .schema import validate_metric_set


def definition_document(definition):
    """Serialize an immutable SDK declaration without deepcopying mapping proxies."""
    def plain(value):
        if is_dataclass(value):
            return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value
    return plain(definition)


def selected_metric_lock(catalog, providers):
    """Keep original source identities when resolving an already frozen closure."""
    refs = set(providers)
    if not catalog.frozen:
        return catalog.snapshot(provider_refs=refs).lock
    frozen = catalog._frozen_snapshot["lock"]
    selected = {ref: deepcopy(frozen["providers"][ref]) for ref in sorted(refs)}
    projects = {ref.split(":", 2)[-1].split("/", 1)[0] for ref in refs}
    sources = {source for descriptor in selected.values() for source in descriptor["sources"]}
    return {"schema_version": frozen["schema_version"], "providers": selected, "builds": {},
            "projects": {name: deepcopy(frozen["projects"][name]) for name in sorted(projects)},
            "sources": {name: deepcopy(frozen["sources"][name]) for name in sorted(sources)}}


def validate_metric_dependencies(definitions):
    """Validate selected scientific result dependencies before runtime startup."""
    graph = {}
    ranks = {"episode": 0, "task": 1, "run": 2}
    for metric_id, definition in definitions.items():
        graph[metric_id] = []
        for dependency in definition.dependencies:
            source = definitions.get(dependency.metric_id)
            if source is None:
                raise ConfigCompatibilityError(f"metric {metric_id} requires explicitly selected metric {dependency.metric_id}")
            if source.method_version != dependency.method_version:
                raise ConfigCompatibilityError(f"metric {metric_id} requires {dependency.metric_id} method {dependency.method_version}")
            if dependency.scope not in source.scopes:
                raise ConfigCompatibilityError(f"metric {metric_id} requires unsupported {dependency.metric_id} scope {dependency.scope}")
            if min(ranks[scope] for scope in definition.scopes) < ranks[dependency.scope]:
                raise ConfigCompatibilityError(f"metric {metric_id} cannot consume a later {dependency.scope} result")
            graph[metric_id].append(dependency.metric_id)
    active, done = set(), set()
    def visit(metric_id):
        if metric_id in active:
            raise ConfigCompatibilityError(f"metric result dependency cycle includes {metric_id}")
        if metric_id in done:
            return
        active.add(metric_id)
        for dependency in graph[metric_id]:
            visit(dependency)
        active.remove(metric_id)
        done.add(metric_id)
    for metric_id in graph:
        visit(metric_id)


def resolve_metric_selection(document, repository_root, *, catalog=None):
    """Load only enabled config/provider controls; never construct a metric runtime."""
    validate_metric_set(document, "metric_set")
    catalog = catalog or ExtensionCatalog(repository_root, registry_path=registry_path(repository_root))
    configurations, providers, definitions, required = {}, {}, {}, []
    for alias, selection in document["metrics"].items():
        if not selection["enabled"]:
            continue
        normalized = load_module_config(catalog, selection["config"], expected_kind="metric")
        provider = normalized["provider"]
        implementation = load_module(catalog, provider, expected_kind="metric")
        definition = implementation.describe()
        if "run" in definition.scopes:
            raise ConfigCompatibilityError(f"metric {definition.metric_id} declares run-level output, which requires a future canonical storage contract")
        metric_id = definition.metric_id
        if metric_id in providers:
            raise ConfigCompatibilityError(f"metric {metric_id} is selected more than once; aliases must identify distinct metrics")
        configurations[metric_id] = normalized["settings"]
        providers[metric_id] = provider
        definitions[metric_id] = definition
        if selection["required"]:
            required.append(metric_id)
    if not providers:
        raise ConfigCompatibilityError("metric set must explicitly enable at least one metric")
    validate_metric_dependencies(definitions)
    lock = selected_metric_lock(catalog, providers.values())
    return MetricSetSettings(tuple(sorted(providers)), tuple(sorted(required)), configurations,
                             providers, definitions, lock)
