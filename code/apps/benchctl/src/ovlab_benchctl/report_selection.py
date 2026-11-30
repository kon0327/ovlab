"""Resolve only the report provider explicitly selected by a configuration."""
from __future__ import annotations

from copy import deepcopy

from .errors import ConfigCompatibilityError
from .extensions import ExtensionCatalog
from .module_catalog import load_module, load_module_config
from .policy_plugins import registry_path
from .report_settings import ReportSelection, plain


def selected_report_lock(catalog, provider):
    """Retain original source identities for controls loaded from frozen bytes."""
    if not catalog.frozen:
        return catalog.snapshot(provider_refs=[provider]).lock
    frozen = catalog._frozen_snapshot["lock"]
    selected = deepcopy(frozen["providers"][provider])
    project = provider.split(":", 2)[-1].split("/", 1)[0]
    return {"schema_version": frozen["schema_version"], "providers": {provider: selected}, "builds": {},
            "projects": {project: deepcopy(frozen["projects"][project])},
            "sources": {name: deepcopy(frozen["sources"][name]) for name in sorted(selected["sources"])}}


def resolve_report_selection(reference, repository_root, *, catalog=None):
    """Resolve inheritance/control hooks without plotting imports or build effects."""
    catalog = catalog or ExtensionCatalog(repository_root, registry_path=registry_path(repository_root))
    config = load_module_config(catalog, reference, expected_kind="report")
    provider = config["provider"]
    module = load_module(catalog, provider, expected_kind="report")
    if "profile" not in config:
        raise ConfigCompatibilityError("report configuration requires an explicit supported profile")
    return ReportSelection(provider, config["profile"], config["settings"], plain(module.describe()),
                           selected_report_lock(catalog, provider))


def report_selection_for_experiment(repository_root, experiment, *, builder=None, catalog=None):
    from .config_bundle import ConfigBundleBuilder
    builder = builder or ConfigBundleBuilder(repository_root)
    document = builder.load_component(str(experiment).removeprefix("configs/"), "experiment")
    return resolve_report_selection(document["reporting"]["config"], repository_root, catalog=catalog)
