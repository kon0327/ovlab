"""Select standard metric providers through the public catalog and SDK factory."""
from pathlib import Path

from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_metric_sdk.plugin import MetricModule

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "modules/metrics-standard"


def standard_control(provider_id):
    catalog = ExtensionCatalog(ROOT, document={"schema_version": "ovlab.extensions/v1", "projects": {
        "metrics-standard": {"source": {"kind": "local", "path": str(PROJECT)}}}})
    return catalog.load_provider(f"module:metric:metrics-standard/{provider_id}", expected_kind="metric",
                                 api_version=MetricModule.api_version, contract=MetricModule)


def standard_runtime(provider_id, settings=None):
    control = standard_control(provider_id)
    runtime = control.create_runtime(control.normalize_config(settings or {}, "test metric settings"))
    runtime.validate_definition(control.describe())
    return runtime


def standard_metric(provider_id, settings=None):
    runtime = standard_runtime(provider_id, settings)
    runtime.plugin.default_config = runtime.config
    return runtime.plugin


def standard_registry(metric_ids=None):
    """Explicit test selection, with the same SDK dependencies as public modules."""
    import json
    from ovlab_metrics import MetricRegistry

    selected = None if metric_ids is None else set(metric_ids)
    plugins, dependencies, found = [], {}, set()
    for provider in json.loads((PROJECT / "extension.json").read_text())["providers"]:
        control = standard_control(provider)
        definition = control.describe()
        if selected is not None and definition.metric_id not in selected:
            continue
        plugins.append(standard_metric(provider))
        dependencies[definition.metric_id] = definition.dependencies
        found.add(definition.metric_id)
    if selected is not None and found != selected:
        raise ValueError(f"unavailable test metric implementations: {sorted(selected - found)}")
    return MetricRegistry(plugins, dependencies=dependencies)


def standard_configurations(configurations):
    """Decode explicit recorded settings through the selected standard factories."""
    import json
    from ovlab_metrics import canonical_config

    providers = {standard_control(name).describe().metric_id: name
                 for name in json.loads((PROJECT / "extension.json").read_text())["providers"]}
    return {metric_id: standard_runtime(providers[metric_id], canonical_config(value)).config
            for metric_id, value in configurations.items()}


def register_standard_project(repository):
    """Give an isolated test checkout an explicit registration, not an import fallback."""
    import json

    registry = Path(repository) / "plugins/registry.json"
    registry.parent.mkdir(parents=True, exist_ok=True)
    document = json.loads(registry.read_text()) if registry.is_file() else {
        "schema_version": "ovlab.extensions/v1", "projects": {},
    }
    document["projects"]["metrics-standard"] = {"source": {"kind": "local", "path": str(PROJECT)}}
    registry.write_text(json.dumps(document, indent=2) + "\n")
