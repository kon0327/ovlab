"""Project-level plugin inspection and control API checks without model loading."""
from copy import deepcopy

from .errors import ConfigCompatibilityError, ConfigError, ConfigReferenceError, ConfigSchemaError
from .plugin_sources import inspect_sources
from .policy_plugins import LoadedPolicyPlugin, registry_document


def project_plugins(root, project, *, registry=None):
    document = registry if registry is not None else registry_document(root)
    if project not in document.get("projects", {}):
        raise ConfigReferenceError(f"unknown plugin project: {project}")
    return [LoadedPolicyPlugin(deepcopy(descriptor), root, document)
            for descriptor in document["plugins"].values() if descriptor.get("project") == project]


def project_roles(document, project=None):
    """Select complete project builds, excluding infrastructure recipes."""
    projects = document.get("projects", {})
    if project is not None and project not in projects:
        raise ConfigReferenceError(f"unknown plugin project: {project}")
    selected = {project} if project is not None else set(projects)
    return [name for name, recipe in document["builds"].items() if recipe.get("project") in selected]


def project_sources(document, project):
    if project not in document.get("projects", {}):
        raise ConfigReferenceError(f"unknown plugin project: {project}")
    sources = [document["projects"][project]["source_id"]]
    for variant in document["plugins"].values():
        if variant.get("project") == project:
            sources.extend(variant.get("sources", []))
    for role in project_roles(document, project):
        sources.extend(document["builds"][role].get("sources", []))
    return list(dict.fromkeys(sources))


def _catalog(root):
    from .extensions import ExtensionCatalog
    from .plugin_projects import read_document
    from .policy_plugins import registry_path
    path = registry_path(root)
    if read_document(path).get("schema_version") == "ovlab.extensions/v1":
        return ExtensionCatalog(root, registry_path=path)
    return None


def list_projects(root, *, category="plugin"):
    catalog = _catalog(root)
    if catalog is not None:
        rows = []
        for row in catalog.list_projects():
            if row.get("category") not in {category, None}:
                continue
            row["kind"] = "unknown"
            row["variants"] = []
            if row.get("status") == "available":
                manifest = catalog.project_manifest(row["id"])
                row["kind"] = ",".join(dict.fromkeys(item["kind"] for item in manifest["providers"].values())) or "configuration"
                row["variants"] = [item.get("id", name) for name, item in manifest["providers"].items()]
            rows.append(row)
        return rows
    if category != "plugin":
        return []
    document = registry_document(root)
    return [{"id": name, "kind": metadata.get("kind", "policy"), "version": metadata["version"],
             "source": deepcopy(document["sources"][metadata["source_id"]]),
             "variants": [item["id"] for item in document["plugins"].values() if item.get("project") == name]}
            for name, metadata in document.get("projects", {}).items()]


def inspect_project(root, name, *, category="plugin"):
    catalog = _catalog(root)
    if catalog is not None:
        manifest = catalog.project_manifest(name)
        if manifest["category"] != category:
            raise ConfigReferenceError(f"project {name} is not a {category}")
        metadata = catalog.project_metadata(name)
        variants = [{"id": local_id, **deepcopy(item), "provider_ref": f"{category}:{item['kind']}:{name}/{local_id}"}
                    for local_id, item in manifest["providers"].items()]
        return {**metadata, "kind": ",".join(dict.fromkeys(item["kind"] for item in variants)) or "configuration",
                "source": deepcopy(catalog.document["projects"][name]["source"]),
                "variants": variants, "sources": [{"id": key, "selection": value}
                                                       for key, value in catalog.project_sources(name).items()]}
    document = registry_document(root)
    variants = project_plugins(root, name, registry=document)
    metadata = document["projects"][name]
    return {"id": name, **deepcopy(metadata), "kind": metadata.get("kind", "policy"),
            "source": deepcopy(document["sources"][metadata["source_id"]]),
            "variants": [deepcopy(plugin.descriptor) for plugin in variants],
            "sources": inspect_sources(root, project_sources(document, name), registry=document)}


def _check_templates(root, templates, *, category, name):
    """Compose and validate declarations without resolving runtime resources."""
    from .config_bundle import ConfigBundleBuilder, _COMPONENT_KINDS
    from .policy_plugins import registry_scope
    from .schema import VALIDATORS, validate, validate_experiment, validate_policy
    from .strict_yaml import load
    from .training_errors import TrainingProfileError

    builder = ConfigBundleBuilder(root)
    aliases = {"evaluate": "experiment", "train": "training", "deploy": "deployment",
               "execution": "execution_profile", "registry": "resource_registry"}
    checked = {}

    def check(reference, kind):
        key = (reference, kind)
        if key in checked:
            return checked[key]
        document = builder.load_component(reference, kind, validate_document=False)
        complete = True
        if kind == "training":
            from .training_plugins import backend_for_profile
            backend = backend_for_profile(document, root)
            backend.validate_profile_template(document)
            try:
                backend.validate_profile(document)
            except TrainingProfileError:
                complete = False
        elif kind in {"experiment", "policy"}:
            if kind == "experiment":
                validate_experiment(document, reference, partial=True)
            else:
                validate_policy(document, reference, checkpoint_template=True)
            try:
                validate(document, reference, kind, repository_root=root)
            except ConfigError:
                # Template-specific validation already checked present values;
                # a missing experiment section or adapter binding is explicit.
                complete = False
        else:
            validate(document, reference, kind, repository_root=root)
        if kind in {"experiment", "deployment"}:
            for component, child in document.get("components", {}).items():
                complete = check(child, _COMPONENT_KINDS[component]) and complete
            registry = document.get("resources", {}).get("registry")
            if registry:
                complete = check(registry, "resource_registry") and complete
        checked[key] = complete
        return complete

    results = []
    with registry_scope(root):
        for template_kind, paths in templates.items():
            for relative in paths:
                reference = f"{category}://{name}/{relative}"
                if not builder.references.source(reference).is_file():
                    raise ConfigReferenceError(f"{category} {name} is missing its configuration template: {relative}")
                kind = aliases.get(template_kind, template_kind)
                if kind not in VALIDATORS and kind != "training":
                    kind = load(builder.references.source(reference)).get("kind")
                    if not isinstance(kind, str) or not kind:
                        raise ConfigSchemaError(f"{reference}.kind must be a non-empty string")
                results.append({"reference": reference, "kind": kind, "complete": check(reference, kind)})
    return results


def check_project(root, name, *, category="plugin"):
    catalog = _catalog(root)
    if catalog is not None:
        info = inspect_project(root, name, category=category)
        variants = []
        for item in info["variants"]:
            if category == "module":
                from .module_catalog import module_contract
                contract = module_contract(item["kind"])
            elif item["kind"] == "policy":
                from ovlab_policy_sdk.plugin import PolicyPlugin
                contract = PolicyPlugin
            elif item["kind"] == "benchmark":
                from ovlab_benchmarks import BenchmarkPlugin
                contract = BenchmarkPlugin
            elif item["kind"] == "dataset":
                from ovlab_core.datasets import DatasetProvider
                contract = DatasetProvider
            else:
                raise ConfigCompatibilityError(f"SDK control checking is not supported yet for {category}/{item['kind']}")
            if category == "module":
                from .module_catalog import load_module
                implementation = load_module(catalog, item["provider_ref"], expected_kind=item["kind"])
            else:
                implementation = catalog.load_provider(item["provider_ref"], expected_kind=item["kind"], api_version=contract.api_version, contract=contract)
            variants.append({"id": item["id"], "kind": item["kind"], "config_type": item.get("config_type"), "api_version": implementation.api_version})
        if category == "module":
            from .module_catalog import load_module_config
            template_checks = []
            for kind, paths in info["config_templates"].items():
                if kind not in {"metric", "metric_set", "quantization", "report"}:
                    raise ConfigSchemaError(f"module {name} declares unsupported template category {kind!r}")
                for relative in paths:
                    reference = f"module://{name}/{relative}"
                    if kind == "metric_set":
                        from .config_bundle import ConfigBundleBuilder
                        from .metric_selection import resolve_metric_selection
                        document = ConfigBundleBuilder(root).load_component(reference, "metric_set")
                        resolve_metric_selection(document, root)
                    else:
                        document = load_module_config(catalog, reference, expected_kind=kind, expected_project=name)
                    template_checks.append({"reference": reference, "kind": kind, "complete": True})
        else:
            template_checks = _check_templates(root, info["config_templates"], category=category, name=name)
        return {"id": name, "valid": True, "category": category, "kind": info["kind"],
                "checks": ["manifest", "configuration_templates", *(["sdk_control_api"] if variants else [])],
                "templates": [item["reference"] for item in template_checks], "template_checks": template_checks,
                "variants": variants, "runtime_tested": False,
                "model_loaded": False}
    document = registry_document(root)
    plugins = project_plugins(root, name, registry=document)
    metadata = document["projects"][name]
    if metadata.get("kind", "policy") == "policy" and not plugins:
        raise ConfigCompatibilityError(f"policy plugin {name} declares no policy variants")
    template_checks = _check_templates(root, metadata.get("config_templates", {}), category=category, name=name)
    variants = [{"id": plugin.descriptor["id"], "config_type": plugin.descriptor["config_type"],
                 "api_version": plugin.implementation.api_version} for plugin in plugins]
    return {"id": name, "valid": True, "kind": metadata.get("kind", "policy"),
            "checks": ["manifest", "configuration_templates", "sdk_control_api"],
            "templates": [item["reference"] for item in template_checks], "template_checks": template_checks,
            "variants": variants, "runtime_tested": False, "model_loaded": False}
