"""Selected report Docker wiring stays outside scientific worker closures."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ovlab_benchctl import report_requests
from ovlab_benchctl.errors import ConfigReferenceError


def _command(*args, **kwargs):
    from ovlab_benchctl.execution_engines import DockerEngine
    request = report_requests.report_request(*args, **kwargs)
    return list(DockerEngine().compile(request).arguments)


def _environment(tmp_path):
    runs, exports = tmp_path / "runs", tmp_path / "exports"
    runs.mkdir()
    exports.mkdir()
    return {"OVLAB_RUNS_ROOT": str(runs), "OVLAB_EXPORTS_ROOT": str(exports),
            "OVLAB_DATA_ROOT": str(tmp_path), "OVLAB_REPORT_CONFIG": "module://example/report.yaml"}


def _selected(monkeypatch):
    calls = []
    def selected(root, arguments, **kwargs):
        calls.append((root, arguments, kwargs))
        return SimpleNamespace(document=lambda: {"provider": "module:report:fixture/main"}), {
            "report": {"image_id": "sha256:" + "a" * 64}}
    monkeypatch.setattr(report_requests, "selected_launch_execution", selected)
    return calls


def test_render_launch_uses_selected_image_and_frozen_identity_without_registry_mount(tmp_path, monkeypatch):
    env = _environment(tmp_path)
    calls = _selected(monkeypatch)
    command = _command(tmp_path, ["report", "publish", "--run", "fixture", "--json"], environment=env)
    assert len(calls) == 1
    assert command[-6] == "sha256:" + "a" * 64
    assert "OVLAB_MODULE_ARTIFACT_ROOT=/opt/ovlab/module-artifact" in command
    assert any(value.startswith("OVLAB_REPORT_SELECTION=") for value in command)
    assert any(value.startswith("OVLAB_REPORT_EXECUTION=") for value in command)
    assert not any("/opt/ovlab/configs" in value for value in command)
    assert f"type=bind,source={env['OVLAB_RUNS_ROOT']},target={env['OVLAB_RUNS_ROOT']},readonly" in command
    assert f"type=bind,source={env['OVLAB_EXPORTS_ROOT']},target={env['OVLAB_EXPORTS_ROOT']}" in command


def test_overview_translates_readonly_snapshots_and_writable_output(tmp_path, monkeypatch):
    env = _environment(tmp_path)
    _selected(monkeypatch)
    plan = Path(env["OVLAB_RUNS_ROOT"]) / "experiment/.experiment/plan.json"
    result = plan.with_name("result.json")
    output = Path(env["OVLAB_EXPORTS_ROOT"]) / "experiment"
    command = _command(tmp_path, ["report", "overview", "--plan", str(plan),
        "--result=" + str(result), "--output", str(output), "--config", env["OVLAB_REPORT_CONFIG"]], environment=env)
    assert command[command.index("--plan") + 1] == str(plan)
    assert "--result=" + str(result) in command
    assert command[command.index("--output") + 1] == str(output)
    with pytest.raises(ConfigReferenceError, match="inside"):
        _command(tmp_path, ["report", "overview", "--plan", "/outside/plan.json"], environment=env)


def test_verification_uses_neutral_base_without_loading_provider(tmp_path, monkeypatch):
    env = _environment(tmp_path)
    env.pop("OVLAB_REPORT_CONFIG")
    def forbidden(*args, **kwargs):
        raise AssertionError("verification must not resolve a report provider")
    monkeypatch.setattr(report_requests, "selected_launch_execution", forbidden)
    def docker(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=json.dumps({"Id": "sha256:" + "b" * 64,
            "Config": {"Labels": {"io.github.ovlab.deployment.contract": "canonical-readonly-reporting-v2"}}}))
    command = _command(tmp_path, ["report", "verify", "fixture"], environment=env, runner=docker)
    assert command[-4] == "sha256:" + "b" * 64
    assert f"type=bind,source={env['OVLAB_EXPORTS_ROOT']},target={env['OVLAB_EXPORTS_ROOT']},readonly" in command
    assert not any(value.startswith("OVLAB_REPORT_SELECTION=") for value in command)


def test_recompute_keeps_exact_recorded_image_and_no_exports_mount(tmp_path, monkeypatch):
    from ovlab_benchctl import module_execution
    env = _environment(tmp_path)
    expected = "sha256:" + "c" * 64
    monkeypatch.setattr(module_execution, "recorded_recompute_image", lambda root, run, **kwargs: expected)
    command = _command(tmp_path, ["report", "recompute", "fixture", "--json"], environment=env)
    assert command[-5] == expected
    assert not any(f"target={env['OVLAB_EXPORTS_ROOT']}" in value for value in command)
    assert not any(value.startswith("OVLAB_REPORT_EXECUTION=") for value in command)


def test_training_requires_explicit_report_config_before_preparation(tmp_path, monkeypatch):
    env = _environment(tmp_path)
    env.pop("OVLAB_REPORT_CONFIG")
    monkeypatch.setattr(report_requests, "_recorded_execution", lambda *args, **kwargs: None)
    with pytest.raises(ConfigReferenceError, match="--config or OVLAB_REPORT_CONFIG"):
        report_requests.selected_launch_execution(tmp_path, ["train", "report", "--run", "fixture"],
            environment=env, runner=lambda *args, **kwargs: None)


def test_launch_selection_precedence_and_recorded_evaluation_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(report_requests, "_recorded_execution", lambda *args, **kwargs: None)
    from ovlab_benchctl import application, extensions, report_execution, report_selection
    env = _environment(tmp_path)
    source = Path(env["OVLAB_RUNS_ROOT"]) / "fixture"
    source.mkdir()
    (source / "resolved_config.yaml").write_text("reporting:\n  config: module://recorded/report.yaml\n")
    monkeypatch.setattr(application.OvlabApplication, "_benchmark_run", lambda self, run: SimpleNamespace(path=source))
    monkeypatch.setattr(extensions, "ExtensionCatalog", lambda *args, **kwargs: object())
    selected = SimpleNamespace(provider="module:report:fixture/report",
        definition={"output_kinds": ("html", "isolated"), "run_categories": ("evaluate",)})
    references = []
    monkeypatch.setattr(report_selection, "resolve_report_selection", lambda reference, *args, **kwargs:
                        references.append(reference) or selected)
    monkeypatch.setattr(report_execution, "prepare_report_execution", lambda *args, **kwargs: {"report": {}})
    env.pop("OVLAB_REPORT_CONFIG")
    report_requests.selected_launch_execution(tmp_path, ["report", "publish", "--json", "fixture"], environment=env, runner=None)
    assert references[-1] == "module://recorded/report.yaml"
    env["OVLAB_REPORT_CONFIG"] = "module://environment/report.yaml"
    report_requests.selected_launch_execution(tmp_path, ["report", "publish", "fixture"], environment=env, runner=None)
    assert references[-1] == env["OVLAB_REPORT_CONFIG"]
    report_requests.selected_launch_execution(tmp_path, ["report", "publish", "fixture", "--config", "module://explicit/report.yaml"], environment=env, runner=None)
    assert references[-1] == "module://explicit/report.yaml"


@pytest.mark.parametrize("arguments, available_kind, expected_order, historical_html", (
    (["report", "publish", "fixture"], "html", ["html"], False),
    (["report", "publish", "fixture", "--report-enabled", "false"], "isolated", ["isolated"], False),
    (["report", "publish", "fixture"], "isolated", ["html", "isolated"], False),
    (["export", "isolated", "fixture"], "html", ["isolated", "html"], False),
    (["report", "publish", "fixture"], "isolated", ["html", "isolated"], True),
))
def test_recorded_launch_never_resolves_current_authoring_sources(
        tmp_path, monkeypatch, arguments, available_kind, expected_order, historical_html):
    from helpers.report_modules import standard_selection
    from ovlab_benchctl import extensions, report_execution, report_services
    selection = standard_selection()
    execution = {"schema_version": "ovlab.report-execution/v1", "module_hash": selection.module_hash,
        "report": {"artifact_id": "module-" + "a" * 64, "artifact_sha256": "a" * 64,
                   "image_id": "sha256:" + "b" * 64, "base_image_id": "sha256:" + "c" * 64,
                   "build_sha256": "d" * 64, "image": "ovlab-report-execution:report-" + "d" * 64}}
    env = _environment(tmp_path)
    env.pop("OVLAB_REPORT_CONFIG")
    env["OVLAB_REPORTING_IMAGE"] = "must-not-be-used:invalid"
    source = Path(env["OVLAB_RUNS_ROOT"]) / "evaluate/fixture"
    source.mkdir(parents=True)
    (source / "manifest.completed.json").write_text("{}")
    target = tmp_path / "recorded"
    target.mkdir()
    (target / "manifest.json").write_text(json.dumps({"identity_inputs": {
        "selection": {**selection.document(), "execution": execution}}}))
    lookups = []
    def verify(*args, **kwargs):
        lookups.append(kwargs["kind"])
        if historical_html and kwargs["kind"] == "html":
            return {"schema_version": "ovlab.interactive-report/v1", "output": str(tmp_path / "legacy")}
        if kwargs["kind"] != available_kind:
            raise report_services.ConfigReportUnavailableError("no recorded report")
        return {"schema_version": "ovlab.report-bundle/v1", "output": str(target)}
    monkeypatch.setattr(report_services.ReportService, "verify", verify)
    def forbidden(*args, **kwargs):
        raise AssertionError("recorded image selection must not resolve current sources")
    monkeypatch.setattr(extensions, "ExtensionCatalog", forbidden)
    seen = []
    monkeypatch.setattr(report_execution, "recorded_report_image",
        lambda record, **kwargs: seen.append(record["report"]["image_id"]) or record["report"]["image_id"])
    chosen, actual = report_requests.selected_launch_execution(tmp_path,
        arguments, environment=env, runner=forbidden)
    assert chosen.module_hash == selection.module_hash
    assert actual == execution and seen == [execution["report"]["image_id"]]
    assert lookups == expected_order


def test_recorded_provider_must_support_newly_requested_jobs(tmp_path, monkeypatch):
    from ovlab_benchctl.errors import ConfigCompatibilityError
    env = _environment(tmp_path)
    env.pop("OVLAB_REPORT_CONFIG")
    selected = SimpleNamespace(provider="module:report:fixture/main", definition={
        "output_kinds": ("isolated",), "run_categories": ("evaluate",)})
    monkeypatch.setattr(report_requests, "_recorded_execution", lambda *args, **kwargs: (selected, {}))
    with pytest.raises(ConfigCompatibilityError, match="required output kinds.*html"):
        report_requests.selected_launch_execution(tmp_path, ["report", "publish", "fixture"],
            environment=env, runner=lambda *args, **kwargs: pytest.fail("worker must not start"))
