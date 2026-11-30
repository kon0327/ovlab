"""Selected metric control/config closures and immutable scientific identities."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigSchemaError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.metric_selection import resolve_metric_selection, validate_metric_dependencies
from ovlab_benchctl.policy_plugins import registry_scope
from ovlab_benchctl.schema import validate_metric_set
from ovlab_benchctl.strict_yaml import dumps, load
from ovlab_metric_sdk.plugin import MetricDefinition, MetricDependency

ROOT = Path(__file__).resolve().parents[4]
PROVIDER = "module:metric:example-metric/trace-length"


def metric_set(*, alias="friendly", config="module://example-metric/default.yaml", required=False):
    return {"schema_version": "0.1.0", "kind": "metric_set", "id": "local",
            "metrics": {alias: {"config": config, "enabled": True, "required": required}}}


@pytest.fixture
def selected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    project = ROOT / "examples/module-extensions/metric-example"
    registry = {"schema_version": "ovlab.extensions/v1", "projects": {
        "example-metric": {"source": {"kind": "local", "path": str(project)}},
        "unused": {"source": {"kind": "git", "url": "https://unused.invalid/repo", "commit": "a" * 40}},
    }}
    path = root / "plugins/registry.json"
    path.parent.mkdir()
    path.write_text(json.dumps(registry))
    return root, ExtensionCatalog(root, registry_path=path)


def test_enabled_controls_are_normalized_and_disabled_projects_are_not_selected(selected):
    root, catalog = selected
    document = metric_set()
    document["metrics"]["unavailable"] = {"config": "module://unused/never.yaml", "enabled": False, "required": False}
    settings = resolve_metric_selection(document, root, catalog=catalog)
    assert settings.enabled_metric_ids == ("example.trace_length",)
    assert settings.providers == {"example.trace_length": PROVIDER}
    assert settings.configurations == {"example.trace_length": {"multiplier": 1.0}}
    assert settings.selected_lock["projects"].keys() == {"example-metric"}
    assert not (root / "plugins/.cache").exists()
    assert settings.normalized_config_documents()[PROVIDER]["settings"] == {"multiplier": 1.0}


def test_aliases_and_local_override_paths_are_not_scientific_identity(selected):
    root, catalog = selected
    first = resolve_metric_selection(metric_set(alias="one"), root, catalog=catalog)
    override = root / "configs/metrics/another.yaml"
    override.parent.mkdir(parents=True)
    override.write_text("extends: module://example-metric/default.yaml\nsettings:\n  multiplier: 1\n")
    second = resolve_metric_selection(metric_set(alias="renamed", config="metrics/another.yaml"), root, catalog=catalog)
    assert first.module_hash == second.module_hash and first.bindings() == second.bindings()
    override.write_text(override.read_text().replace("multiplier: 1", "multiplier: 2"))
    changed = resolve_metric_selection(metric_set(config="metrics/another.yaml"), root, catalog=catalog)
    assert changed.module_hash != first.module_hash
    assert str(root) not in json.dumps(first.bindings())


def test_duplicate_semantic_ids_are_rejected_even_under_distinct_aliases(selected):
    root, catalog = selected
    document = metric_set()
    document["metrics"]["second"] = deepcopy(document["metrics"]["friendly"])
    with pytest.raises(ConfigCompatibilityError, match="selected more than once"):
        resolve_metric_selection(document, root, catalog=catalog)


@pytest.mark.parametrize("change", (
    lambda doc: doc.update(required=[]),
    lambda doc: doc.update(plugins={}),
    lambda doc: doc["metrics"]["friendly"].update(enabled=False, required=True),
    lambda doc: doc["metrics"]["friendly"].update(enabled="true"),
    lambda doc: doc["metrics"]["friendly"].update(multiplier=2),
))
def test_metric_set_validates_only_neutral_explicit_selection(change):
    document = metric_set()
    change(document)
    with pytest.raises(ConfigSchemaError):
        validate_metric_set(document, "fixture")


def definition(metric_id, *, scopes=("episode", "task"), dependencies=()):
    return MetricDefinition(metric_id, "1", metric_id, "Fixture metric", scopes, "unit", dependencies=dependencies)


def test_dependencies_require_explicit_compatible_scoped_results():
    consumer = definition("consumer", scopes=("task",), dependencies=(MetricDependency("source", "episode", "1"),))
    with pytest.raises(ConfigCompatibilityError, match="explicitly selected"):
        validate_metric_dependencies({"consumer": consumer})
    for source, reason in ((replace(definition("source"), method_version="2"), "method"),
                           (definition("source", scopes=("task",)), "scope")):
        with pytest.raises(ConfigCompatibilityError, match=reason):
            validate_metric_dependencies({"consumer": consumer, "source": source})
    validate_metric_dependencies({"consumer": consumer, "source": definition("source")})


def test_dependency_cycles_and_future_scope_are_rejected():
    first = definition("first", dependencies=(MetricDependency("second", "episode", "1"),))
    second = definition("second", dependencies=(MetricDependency("first", "episode", "1"),))
    with pytest.raises(ConfigCompatibilityError, match="cycle"):
        validate_metric_dependencies({"first": first, "second": second})
    first = definition("first", scopes=("episode",), dependencies=(MetricDependency("second", "task", "1"),))
    with pytest.raises(ConfigCompatibilityError, match="later task"):
        validate_metric_dependencies({"first": first, "second": definition("second", scopes=("task",))})
    # A provider exposing episode results cannot depend on a later task result,
    # even when its episode results also support generic task aggregation.
    first = replace(first, scopes=("episode", "task"))
    with pytest.raises(ConfigCompatibilityError, match="later task"):
        validate_metric_dependencies({"first": first, "second": definition("second", scopes=("task",))})


def test_control_selection_and_immutable_bindings_are_stdlib_only(selected):
    root, _ = selected
    script = '''
import importlib.abc,json,sys
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'numpy','torch','ovlab_core','ovlab_runner','ovlab_metrics'}:
   raise AssertionError('runtime import: '+fullname)
sys.meta_path.insert(0,Reject())
from ovlab_benchctl.metric_selection import resolve_metric_selection
settings=resolve_metric_selection(json.loads(sys.argv[2]),sys.argv[1])
assert settings.configurations['example.trace_length']['multiplier']==1.0
try: settings.configurations['example.trace_length']['multiplier']=2
except TypeError: pass
else: raise AssertionError('mutable normalized scientific config')
print(settings.module_hash)
'''
    result = subprocess.run([sys.executable, "-c", script, str(root), json.dumps(metric_set())],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("control_dependency", (False, True))
def test_host_frozen_metric_hash_and_override_closure_survive_source_removal(tmp_path, control_dependency):
    root = tmp_path / "host"
    shutil.copytree(ROOT / "config", root / "config")
    project = tmp_path / "independent-metric"
    shutil.copytree(ROOT / "examples/module-extensions/metric-example", project,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build"))
    support = tmp_path / "external-control"
    package = "controlled_metric" if control_dependency else "bundled_metric"
    (project / "src/example_metric").rename(project / "src" / package)
    manifest = json.loads((project / "extension.json").read_text())
    manifest["providers"]["trace-length"]["entrypoint"] = f"{package}.plugin:plugin"
    if control_dependency:
        support.mkdir()
        (support / "fixture_metric_support.py").write_text("VALUE = 13\n")
        control = project / "src" / package / "plugin.py"
        control.write_text("from fixture_metric_support import VALUE\nassert VALUE == 13\n" + control.read_text())
        manifest["sources"] = {"control": {"kind": "local", "path": str(support)}}
        descriptor = manifest["providers"]["trace-length"]
        descriptor.update(entrypoint=f"{package}.plugin:plugin", sources=["control"], control_sources=["control"])
    (project / "extension.json").write_text(json.dumps(manifest))
    asset = project / "assets/template.json"
    asset.parent.mkdir()
    asset.write_text('{"selected_resource": true}')
    (project / "src" / package / "plugin.py").chmod(0o744)
    registration = {"schema_version": "ovlab.extensions/v1", "projects": {
        "example-metric": {"source": {"kind": "local", "path": str(project)}}}}
    registry = root / "plugins/registry.json"
    registry.parent.mkdir()
    registry.write_text(json.dumps(registration))
    override = root / "configs/metric.yaml"
    override.parent.mkdir()
    override.write_text("extends: module://example-metric/default.yaml\nsettings:\n  multiplier: 2\n")
    (root / "configs/metric-set.yaml").write_text(dumps(metric_set(config="metric.yaml")))
    experiment = load(ROOT / "examples/experiments/mock-smoke.yaml")
    experiment["components"]["metrics"] = "metric-set.yaml"
    (root / "configs/evaluate.yaml").write_text(dumps(experiment))
    with registry_scope(root, {"OVLAB_EXTENSION_REGISTRY": str(registry)}):
        builder = ConfigBundleBuilder(root)
        host = resolve_metric_selection(metric_set(config="metric.yaml"), root)
        bundle = builder.build("evaluate.yaml", None)
        paths = {item["path"] for item in bundle.files}
        assert {"metric.yaml", "modules/configs/example-metric/default.yaml",
                "modules/projects/example-metric/assets/template.json",
                f"modules/projects/example-metric/src/{package}/plugin.py"} <= paths
        module_control = next(item for item in bundle.files if item["path"].endswith(f"src/{package}/plugin.py"))
        assert module_control["executable"] == 0o100
        if control_dependency:
            assert "modules/sources/example-metric/control/fixture_metric_support.py" in paths
        with builder.materialize(bundle) as temporary:
            worker = tmp_path / "worker"
            shutil.copytree(temporary, worker / "configs")
    shutil.rmtree(root)
    shutil.rmtree(project)
    if support.exists():
        shutil.rmtree(support)
    script = '''
import sys
from pathlib import Path
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.metric_selection import resolve_metric_selection
root=Path(sys.argv[1])
builder=ConfigBundleBuilder(root)
document=builder.load_component('metric-set.yaml','metric_set')
settings=resolve_metric_selection(document,root)
assert settings.module_hash == sys.argv[2]
assert settings.configurations['example.trace_length']['multiplier'] == 2.0
import importlib
module = importlib.import_module(sys.argv[3]+'.plugin')
assert Path(module.__file__).is_relative_to(root)
assert Path(module.__file__).stat().st_mode & 0o111 == 0o100
assert (Path(module.__file__).parents[2]/'assets/template.json').read_text() == '{"selected_resource": true}'
'''
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "OVLAB_ROOT": str(worker), "OVLAB_EXTENSION_REGISTRY": str(worker / "configs/extensions/registry.json"),
                   "OVLAB_PLUGIN_REGISTRY": str(worker / "configs/plugins/registry.json")}
    completed = subprocess.run([sys.executable, "-c", script, str(worker), host.module_hash, package],
                               env=environment, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
