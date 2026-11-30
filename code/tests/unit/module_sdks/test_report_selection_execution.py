"""Report execution has its own immutable closure, independent of science."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_artifacts import verify_module_artifact
from ovlab_benchctl.report_execution import (
    prepare_report_execution, recorded_report_image, report_execution_plan, validate_report_capabilities,
    validate_report_execution,
)
from ovlab_benchctl.report_runtime import (
    publication_identity, selected_report_module, selection_from_environment,
)
from ovlab_benchctl.report_selection import resolve_report_selection
from ovlab_benchctl.report_settings import ReportSelection
from ovlab_benchctl.schema import validate_experiment
from ovlab_benchctl.strict_yaml import load

ROOT = Path(__file__).resolve().parents[4]
REF = "module:report:example-report/summary"


class Docker:
    def __init__(self):
        self.images, self.calls, self.builds = {}, [], []
        self.add("reporting:local", "a" * 64)

    def add(self, tag, digest, labels=None):
        row = {"Id": "sha256:" + digest, "Config": {"Labels": labels or {}}}
        self.images[tag] = self.images[row["Id"]] = row
        return row

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        assert command[:3] == ["docker", "image", "inspect"]
        row = self.images.get(command[-1])
        return SimpleNamespace(returncode=0 if row else 1, stdout=json.dumps(row) if row else "")

    def builder(self, artifact_path, *, base_image, image, dry_run=False, **kwargs):
        artifact = verify_module_artifact(artifact_path)
        base = self.images[base_image]["Id"]
        signature = hashlib.sha256((artifact.artifact_id + base).encode()).hexdigest()
        if not dry_run:
            self.builds.append((artifact.purpose, image))
            self.add(image, hashlib.sha256((signature + "image").encode()).hexdigest(), {
                "io.github.ovlab.module-artifact.sha256": artifact.sha256,
                "io.github.ovlab.module-build.sha256": signature,
                "io.github.ovlab.module-purpose": artifact.purpose,
                "io.github.ovlab.module-base.image": base})
        return {"base_image_id": base, "build_sha256": signature}


@pytest.fixture
def selected(tmp_path, monkeypatch):
    root, project = tmp_path / "host", tmp_path / "source"
    shutil.copytree(ROOT / "examples/module-extensions/report-example", project,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build"))
    registry = root / "plugins/registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": {
        "example-report": {"source": {"kind": "local", "path": str(project)}},
        "unused": {"source": {"kind": "git", "url": "https://unused.invalid/x", "commit": "a" * 40}}}}))
    catalog = ExtensionCatalog(root, registry_path=registry)
    selection = resolve_report_selection("module://example-report/default.yaml", root, catalog=catalog)
    docker = Docker()
    monkeypatch.setattr("ovlab_benchctl.module_build.build_module_image", docker.builder)
    return SimpleNamespace(root=root, project=project, catalog=catalog, selection=selection,
                           docker=docker, store=tmp_path / "data/modules")


def prepare(selected):
    return prepare_report_execution(selected.root, selected.selection, reporting_image="reporting:local",
        store_root=selected.store, offline=True, runner=selected.docker, catalog=selected.catalog)


def test_report_selection_is_explicit_immutable_and_portable(selected):
    s = selected.selection
    assert s.provider == REF and s.profile == "summary"
    assert s.settings == {"title": "Recorded metric summary", "indent": 2}
    assert set(s.selected_lock["projects"]) == {"example-report"}
    assert str(selected.root) not in json.dumps(s.document())
    assert ReportSelection.from_document(s.document()).document() == s.document()
    with pytest.raises(TypeError):
        s.settings["indent"] = 3
    with pytest.raises(TypeError):
        s.definition["profiles"][0]["description"] = "edited"


def test_local_report_overrides_are_normalized_and_alias_paths_do_not_change_identity(selected):
    override = selected.root / "configs/report/local.yaml"
    override.parent.mkdir(parents=True)
    override.write_text("extends: module://example-report/default.yaml\nid: local-alias\nsettings:\n  indent: 2\n")
    same = resolve_report_selection("report/local.yaml", selected.root, catalog=selected.catalog)
    assert same.module_hash == selected.selection.module_hash
    override.write_text(override.read_text().replace("indent: 2", "indent: 3"))
    changed = resolve_report_selection("report/local.yaml", selected.root, catalog=selected.catalog)
    assert changed.module_hash != same.module_hash


def test_report_profile_must_be_explicit(selected):
    override = selected.root / "configs/report/no-profile.yaml"
    override.parent.mkdir(parents=True)
    override.write_text(f"schema_version: '0.1.0'\nkind: report\nprovider: {REF}\nsettings: {{}}\n")
    with pytest.raises(ConfigCompatibilityError, match="explicit supported profile"):
        resolve_report_selection("report/no-profile.yaml", selected.root, catalog=selected.catalog)


def test_controls_and_execution_planning_import_no_numeric_or_renderer_stacks(selected):
    script = '''
import importlib.abc,json,sys
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'numpy','matplotlib','jinja2','torch','ovlab_runner','ovlab_core','ovlab_metrics'}:
   raise AssertionError('runtime import: '+fullname)
sys.meta_path.insert(0,Reject())
from ovlab_benchctl.report_selection import resolve_report_selection
from ovlab_benchctl.report_execution import report_execution_plan
s=resolve_report_selection('module://example-report/default.yaml',sys.argv[1])
assert report_execution_plan(s,reporting_image='reporting:local')['side_effects_performed'] is False
print(s.module_hash)
'''
    result = subprocess.run([sys.executable, "-c", script, str(selected.root)],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not selected.store.exists() and not selected.docker.calls


def test_builds_only_report_artifact_and_image_and_reuses_exact_bytes(selected):
    first = prepare(selected)
    assert validate_report_execution(first) == first
    assert len(selected.docker.builds) == 1 and selected.docker.builds[0][0] == "report"
    assert first == prepare(selected) and len(selected.docker.builds) == 1
    receipts = list((selected.store / "report-executions").glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt == {"execution": first, "selection": selected.selection.document()}
    artifact = verify_module_artifact(selected.store / "artifacts" / first["report"]["artifact_id"])
    assert set(artifact.manifest["lock"]["providers"]) == {REF}
    assert set(artifact.manifest["configs"]) == {REF}
    assert "unused" not in json.dumps(artifact.manifest)
    assert publication_identity(selected.selection, first)["execution"] == first


def test_capability_mismatch_fails_without_build_or_runtime_effects(selected):
    validate_report_capabilities(selected.selection, output_kinds=("json",), run_categories=("evaluate", "train"))
    with pytest.raises(ConfigCompatibilityError, match="required output kinds.*grouped.*overview"):
        validate_report_capabilities(selected.selection, output_kinds=("grouped", "overview"), run_categories=("evaluate",))
    with pytest.raises(ConfigCompatibilityError, match="required run categories.*future"):
        validate_report_capabilities(selected.selection, output_kinds=("json",), run_categories=("future",))
    assert not selected.docker.calls and not selected.store.exists()


def test_new_workload_rejects_unsupported_canonical_schema_before_build(selected):
    from dataclasses import replace
    validate_report_capabilities(selected.selection, output_kinds=("html", "isolated"),
        run_categories=("evaluate",), canonical_schemas=("ovlab-run/1.0.0",))
    incompatible = replace(selected.selection, definition={**selected.selection.definition,
        "canonical_schemas": ("ovlab.training-run/v1",)})
    with pytest.raises(ConfigCompatibilityError, match="required canonical schemas.*ovlab-run"):
        validate_report_capabilities(incompatible, output_kinds=("html", "isolated"),
            run_categories=("evaluate",), canonical_schemas=("ovlab-run/1.0.0",))
    assert not selected.docker.calls and not selected.store.exists()


def test_composed_report_image_is_unwrapped_to_original_base(selected):
    first = prepare(selected)
    assert prepare_report_execution(selected.root, selected.selection,
        reporting_image=first["report"]["image_id"], store_root=selected.store, offline=True,
        runner=selected.docker, catalog=selected.catalog) == first
    assert len(selected.docker.builds) == 1


def test_changed_report_source_rejected_before_image_build(selected):
    (selected.project / "README.md").write_text("changed after config resolution\n")
    with pytest.raises(ConfigCompatibilityError, match="sources changed"):
        prepare(selected)
    assert selected.docker.builds == []


def test_exact_report_image_remains_selectable_without_host_source_or_store(selected):
    execution = prepare(selected)
    shutil.rmtree(selected.project)
    shutil.rmtree(selected.store)
    assert recorded_report_image(execution, runner=selected.docker) == execution["report"]["image_id"]
    del selected.docker.images[execution["report"]["image_id"]]
    with pytest.raises(ConfigReferenceError, match="unavailable locally"):
        recorded_report_image(execution, runner=selected.docker)


@pytest.mark.parametrize("change", (
    lambda d: d.update(module_hash="bad"), lambda d: d.update(schema_version="wrong"),
    lambda d: d["report"].update(image="current:latest"), lambda d: d["report"].update(image_id="current:latest"),
    lambda d: d["report"].update(artifact_sha256="f" * 64), lambda d: d.update(extra=True),
))
def test_execution_record_rejects_malformed_or_mutable_identity(selected, change):
    execution = prepare(selected)
    change(execution)
    with pytest.raises(ConfigSchemaError):
        validate_report_execution(execution)


def test_runtime_loads_exact_frozen_sources_after_original_source_removal(selected, monkeypatch, tmp_path):
    execution = prepare(selected)
    artifact = selected.store / "artifacts" / execution["report"]["artifact_id"]
    image = tmp_path / "image.json"
    image.write_text(json.dumps({**execution["report"], "purpose": "report"}))
    monkeypatch.setattr("ovlab_benchctl.report_runtime._IMAGE_METADATA", image)
    shutil.rmtree(selected.project)
    shutil.rmtree(selected.root)
    env = {"OVLAB_MODULE_ARTIFACT_ROOT": str(artifact),
           "OVLAB_REPORT_SELECTION": json.dumps(selected.selection.document()),
           "OVLAB_REPORT_EXECUTION": json.dumps(execution)}
    selection, recorded = selection_from_environment(env)
    module = selected_report_module(selection, selected.root, environment=env, execution=recorded)
    assert module.describe().report_id == "example.summary"
    assert Path(sys.modules[type(module).__module__].__file__).is_relative_to(artifact)


@pytest.mark.parametrize("broken", ("missing_execution", "wrong_image", "wrong_selection", "unfrozen"))
def test_wrong_worker_provenance_rejected_before_loading_provider(selected, monkeypatch, tmp_path, broken):
    execution = prepare(selected)
    env = {"OVLAB_MODULE_ARTIFACT_ROOT": str(selected.store / "artifacts" / execution["report"]["artifact_id"])}
    image = tmp_path / "image.json"
    image.write_text(json.dumps({**execution["report"], "purpose": "report"}))
    monkeypatch.setattr("ovlab_benchctl.report_runtime._IMAGE_METADATA", image)
    if broken == "missing_execution": execution = None
    elif broken == "wrong_image": image.write_text("{}")
    elif broken == "wrong_selection": execution["module_hash"] = "f" * 64
    elif broken == "unfrozen": env = {}
    def forbidden(*args, **kwargs): pytest.fail("provider imported before provenance was verified")
    monkeypatch.setattr("ovlab_benchctl.report_runtime.load_module", forbidden)
    with pytest.raises(ConfigCompatibilityError):
        selected_report_module(selected.selection, selected.root, environment=env, execution=execution)


def test_claimed_selection_document_hash_is_verified(selected):
    doc = selected.selection.document()
    doc["settings"]["indent"] = 8
    with pytest.raises(ConfigSchemaError, match="identity differs"):
        ReportSelection.from_document(doc)


@pytest.mark.parametrize("invalid", (None, [], "module:report:example-report/summary"))
def test_invalid_recorded_provider_inventory_is_a_schema_error(selected, invalid):
    doc = selected.selection.document()
    doc["selected_lock"]["providers"] = invalid
    with pytest.raises(ConfigSchemaError, match="single-provider lock"):
        ReportSelection.from_document(doc)


@pytest.mark.parametrize("enabled", (False, True))
def test_complete_experiment_requires_explicit_report_provider_config_for_html_and_export(enabled):
    doc = load(ROOT / "examples/experiments/mock-smoke.yaml")
    doc["reporting"] = {"enabled": enabled}
    with pytest.raises(ConfigSchemaError, match="config"):
        validate_experiment(doc, "experiment")
    doc["reporting"]["config"] = "module://example-report/default.yaml"
    validate_experiment(doc, "experiment")
