"""Derive worker descriptors and deployment recipes from an extension snapshot."""
from copy import deepcopy

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ProviderRef, read_document
from .registry import RUNTIME_SCHEMA


def runtime_document(catalog, *, projects=None):
    """Resolve the selected projects or load the already frozen worker view."""
    if catalog.frozen:
        return read_document(catalog.root / "configs/extensions/runtime.json")
    if catalog.installed_runtime is not None:
        return deepcopy(catalog.installed_runtime)
    if projects is None:
        projects = catalog.document["projects"]
    result = {"schema_version": RUNTIME_SCHEMA, "sources": catalog.infrastructure_sources(),
              "builds": catalog.infrastructure_builds(), "plugins": {}, "benchmarks": {}, "datasets": {}, "projects": {}}
    for name in projects:
        try:
            manifest = catalog.project_manifest(name)
        except (ConfigReferenceError, ConfigSchemaError, ConfigCompatibilityError):
            # This is an inventory projection, not explicit selection. A broken
            # unrelated checkout must not prevent using a healthy provider.
            # Explicit catalog resolution still reports that project's error.
            continue
        if manifest["category"] != "plugin": continue
        result["projects"][name] = catalog.project_metadata(name)
        result["projects"][name]["kind"] = ",".join(dict.fromkeys(value["kind"] for value in manifest["providers"].values()))
        sources = catalog.project_sources(name)
        for source_id, selection in sources.items():
            if selection["kind"] == "git": selection["path"] = f"external/extensions/{source_id}"
        result["sources"].update(sources)
        for role, recipe in catalog.project_builds(name).items():
            recipe["dockerfile"] = f"external/extensions/{name}/self/{recipe['dockerfile']}"
            recipe["locks"] = [f"external/extensions/{name}/self/{path}" for path in recipe.get("locks", [])]
            result["builds"][role] = recipe
        for local_id, declaration in manifest["providers"].items():
            kind = declaration["kind"]
            if kind not in {"policy", "benchmark", "dataset"}: continue
            ref = ProviderRef("plugin", kind, name, local_id)
            descriptor = catalog.resolve_provider(ref).descriptor
            descriptor.setdefault("id", local_id)
            descriptor.update(project=name, provider_ref=str(ref))
            descriptor.setdefault("capabilities", deepcopy(manifest.get("capabilities", {})))
            for hook in ("training", "preparation"):
                if hook in manifest: descriptor.setdefault(hook, deepcopy(manifest[hook]))
            table = {"policy": "plugins", "benchmark": "benchmarks", "dataset": "datasets"}[kind]
            result[table][str(ref)] = descriptor
    return result
