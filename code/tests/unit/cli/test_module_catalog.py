"""Selected module controls, explicit config inheritance and public CLI artifacts."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from ovlab_benchctl.command_parser import build_parser, dispatch
from ovlab_benchctl.command_protocol import CliUsageError
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_catalog import load_module_config, module_config_identity
from ovlab_benchctl.plugin_catalog import check_project
from ovlab_benchctl.registry import registry_scope

ROOT = Path(__file__).resolve().parents[4]
METRIC = "module:metric:example-metric/trace-length"
REPORT = "module:report:example-report/summary"


@pytest.fixture
def selected(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    # Use the same immutable source across tests so cached imports are identical.
    document = {"schema_version": "ovlab.extensions/v1", "projects": {
        "example-metric": {"source": {"kind": "local", "path": str(ROOT / "examples/module-extensions/metric-example")}},
        "example-report": {"source": {"kind": "local", "path": str(ROOT / "examples/module-extensions/report-example")}},
        "unused": {"source": {"kind": "git", "url": "https://example.invalid/unavailable.git", "commit": "a" * 40}},
    }}
    path = root / "registry.json"
    path.write_text(json.dumps(document))
    return root, path, ExtensionCatalog(root, registry_path=path)


def test_semantic_module_checks_validate_templates_without_runtime_or_unused_fetch(selected):
    root, registry, _ = selected
    with registry_scope(root, {"OVLAB_EXTENSION_REGISTRY": str(registry)}):
        for name in ("example-metric", "example-report"):
            result = check_project(root, name, category="module")
            assert result["valid"] and result["template_checks"][0]["complete"]
            assert not result["runtime_tested"]
    assert not (root / "plugins/.cache").exists()


def test_local_override_is_normalized_and_parent_provider_cannot_change(selected):
    root, _, catalog = selected
    override = root / "configs/metrics/custom.yaml"
    override.parent.mkdir(parents=True)
    override.write_text("extends: module://example-metric/default.yaml\nsettings:\n  multiplier: 2\n")
    result = load_module_config(catalog, "configs/metrics/custom.yaml")
    assert result["provider"] == METRIC and result["settings"] == {"multiplier": 2.0}
    first = module_config_identity(result)
    override.write_text(override.read_text().replace("2", "2.0"))
    assert module_config_identity(load_module_config(catalog, "metrics/custom.yaml")) == first
    override.write_text(override.read_text() + f"provider: {REPORT}\n")
    with pytest.raises(ConfigCompatibilityError, match="provider must match"):
        load_module_config(catalog, "metrics/custom.yaml")


@pytest.mark.parametrize("patch,exception,match", [
    ("settings:\n  multiplier: 0\n", ConfigSchemaError, "positive"),
    ("unrecognized: true\n", ConfigSchemaError, "unknown"),
    ("kind: report\n", ConfigCompatibilityError, "kind must match"),
    ("extends: ../../outside.yaml\n", ConfigReferenceError, "escapes"),
])
def test_module_overrides_fail_before_runtime(selected, patch, exception, match):
    root, _, catalog = selected
    path = root / "configs/override.yaml"
    path.parent.mkdir()
    path.write_text("extends: module://example-metric/default.yaml\n" + patch if not patch.startswith("extends:") else patch)
    with pytest.raises(exception, match=match):
        load_module_config(catalog, "override.yaml")


def test_config_cycles_and_unsupported_report_profile(selected):
    root, _, catalog = selected
    (root / "configs").mkdir()
    (root / "configs/a.yaml").write_text("extends: b.yaml\n")
    (root / "configs/b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ConfigSchemaError, match="cycle"):
        load_module_config(catalog, "a.yaml")
    (root / "configs/report.yaml").write_text("extends: module://example-report/default.yaml\nprofile: absent\n")
    with pytest.raises(ConfigCompatibilityError, match="profile is not supported"):
        load_module_config(catalog, "report.yaml")


def test_cli_freeze_normalizes_config_and_stays_usable_without_original_registry(selected, monkeypatch):
    root, registry, _ = selected
    monkeypatch.setenv("OVLAB_ROOT", str(root))
    arguments = ["module", "freeze", "--config", "module://example-metric/default.yaml",
                 "--purpose", "evaluation", "--store", str(root / "artifacts"), "--registry", str(registry), "--json"]
    result, as_json, _ = dispatch(build_parser().parse_args(arguments))
    assert as_json and result["providers"] == [METRIC]
    registry.unlink()
    verified, _, _ = dispatch(build_parser().parse_args(["module", "verify", result["path"], "--json"]))
    assert verified["integrity"] == "verified"
    artifact = json.loads((Path(result["path"]) / "artifact.json").read_text())
    assert artifact["configs"][METRIC]["settings"] == {"multiplier": 1.0}


def test_wrong_purpose_rejects_typed_selection_before_acquisition(selected, monkeypatch):
    root, registry, _ = selected
    monkeypatch.setenv("OVLAB_ROOT", str(root))
    def unexpected(*args, **kwargs):
        raise AssertionError("wrong kind must fail before catalog provider resolution")
    monkeypatch.setattr(ExtensionCatalog, "resolve_provider", unexpected)
    for provider in (METRIC, "plugin:policy:unused/remote"):
        args = build_parser().parse_args(["module", "freeze", "--provider", provider,
            "--purpose", "report", "--store", str(root / "artifacts"), "--registry", str(registry), "--acquire"])
        with pytest.raises(CliUsageError, match="module:report"):
            dispatch(args)
    assert not (root / "artifacts").exists()


def test_config_kind_rejected_before_import(selected, monkeypatch):
    _, _, catalog = selected
    def unexpected(*args, **kwargs):
        raise AssertionError("wrong config kind must fail before control code import")
    monkeypatch.setattr(catalog, "load_provider", unexpected)
    with pytest.raises(ConfigCompatibilityError, match="expected 'metric'"):
        load_module_config(catalog, "module://example-report/default.yaml", expected_kind="metric")
    with pytest.raises(ConfigCompatibilityError, match="owned by different"):
        load_module_config(catalog, "module://example-report/default.yaml", expected_project="different")


def test_common_loader_rejects_matching_but_unsupported_api(tmp_path):
    source = tmp_path / "source"
    shutil.copytree(ROOT / "examples/module-extensions/metric-example", source)
    manifest = json.loads((source / "extension.json").read_text())
    manifest["providers"]["trace-length"]["api_version"] = "999"
    (source / "extension.json").write_text(json.dumps(manifest))
    plugin = source / "src/example_metric/plugin.py"
    plugin.write_text(plugin.read_text().replace("class TraceLengthModule(MetricModule):", "class TraceLengthModule(MetricModule):\n    api_version = '999'"))
    script = """
import json,sys
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_catalog import load_module
from ovlab_benchctl.errors import ConfigCompatibilityError
catalog=ExtensionCatalog(sys.argv[1],document=json.loads(sys.argv[2]))
try: load_module(catalog,'module:metric:example-metric/trace-length')
except ConfigCompatibilityError as exc: assert 'unsupported metric API' in str(exc)
else: raise AssertionError('self-declared API was accepted')
"""
    document = {"schema_version": "ovlab.extensions/v1", "projects": {"example-metric": {"source": {"kind": "local", "path": str(source)}}}}
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), json.dumps(document)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
