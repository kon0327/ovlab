from __future__ import annotations

import json
from pathlib import Path

import pytest

from ovlab_benchctl.application import OvlabApplication
from ovlab_benchctl.run_references import (
    RunReferenceAmbiguousError,
    RunReferenceUnavailableError,
    resolve_run_reference,
    run_hash,
)


def _run(root: Path, identifier: str) -> Path:
    path = root / identifier
    path.mkdir(parents=True)
    return path


def test_current_run_suffix_is_the_displayed_hash_and_legacy_alias_is_stable():
    current = "libero10-oft_2026-07-30_15-18-22_fd24dff0"
    assert run_hash(current) == "fd24dff0"
    assert run_hash("legacy-run") == run_hash("legacy-run")
    assert len(run_hash("legacy-run")) == 8


def test_scoped_training_run_id_keeps_readable_artifact_and_unique_lookup_key():
    from ovlab_core.experiment_scope import ExperimentScope
    from ovlab_benchctl.training_runs import _run_id
    from ovlab_runner.artifacts.layout import run_key

    scope = ExperimentScope("study", ("model", "ablation"))
    first = _run_id("training-profile", "training-plan-12345678", scope)
    second = _run_id("training-profile", "training-plan-12345678", scope)
    assert first != second
    assert run_key(first) == first
    assert run_key(second) == second
    assert run_hash(first) == first[-8:]


def test_resolver_accepts_exact_id_or_hash_and_exact_id_wins(tmp_path):
    root = tmp_path / "runs"
    identifier = "experiment_2026-07-30_15-18-22_fd24dff0"
    path = _run(root, identifier)
    _run(root, "fd24dff0")

    exact = resolve_run_reference(root, identifier)
    hash_named_exact = resolve_run_reference(root, "fd24dff0")

    assert exact.run_id == identifier and exact.path == path.resolve()
    assert hash_named_exact.run_id == "fd24dff0"


def test_hash_collision_is_rejected_instead_of_selecting_a_run(tmp_path):
    root = tmp_path / "runs"
    _run(root, "first_2026-07-30_15-18-22_deadbeef")
    _run(root, "second_2026-07-30_15-18-23_deadbeef")

    with pytest.raises(RunReferenceAmbiguousError, match="matching IDs"):
        resolve_run_reference(root, "deadbeef")
    with pytest.raises(RunReferenceUnavailableError, match="no run matches"):
        resolve_run_reference(root, "aaaaaaaa")


def test_application_resolves_benchmark_and_training_hash_namespaces(tmp_path):
    data = tmp_path / "data"
    benchmark_id = "benchmark_2026-07-30_15-18-22_1234abcd"
    training_id = "training_2026-07-30_15-18-22_9876fedc"
    _run(data / "runs", benchmark_id)
    _run(data / "training-runs", training_id)
    app = OvlabApplication(tmp_path / "repository", environment={
        "OVLAB_DATA_ROOT": str(data),
        "OVLAB_MODEL_DATA_ROOT": str(data),
    })

    assert app._benchmark_run_id("1234abcd") == benchmark_id
    assert app._benchmark_run_path("1234abcd") == (data / "runs" / benchmark_id).resolve()
    assert app._training_run_id("9876fedc") == training_id


def test_application_routes_categories_through_the_selected_service(tmp_path, monkeypatch):
    from ovlab_benchctl import report_services
    data = tmp_path / "data"
    evaluation = _run(data / "runs/exp-1/evaluate/model-a", "eval-1")
    (evaluation / "manifest.started.json").write_text("{}")
    training = _run(data / "runs/exp-1/train/model-a", "train-1")
    (training / "training-plan.json").write_text("{}")
    app = OvlabApplication(tmp_path, environment={"OVLAB_DATA_ROOT": str(data)})
    calls = []
    class Service:
        def __init__(self, app): self.app = app
        def publish_run(self, reference, *, category="evaluate", **kwargs):
            run = self.app._training_run(reference) if category == "train" else self.app._benchmark_run(reference)
            calls.append(("render", category, run.path))
            return {"ok": True}
        def verify(self, *, category, run_path, **kwargs):
            calls.append(("verify", category, run_path))
            return {"ok": True}
    monkeypatch.setattr(report_services, "ReportService", Service)
    assert app.report_generate("eval-1") == {"ok": True}
    assert app.report_verify("eval-1") == {"ok": True}
    assert app.train_report("train-1") == {"ok": True}
    assert app.train_report("train-1", verify=True) == {"ok": True}
    assert calls == [("render", "evaluate", evaluation), ("verify", "evaluate", evaluation),
                     ("render", "train", training), ("verify", "train", training)]


def test_application_resolves_hash_before_canonical_and_metric_operations(tmp_path, monkeypatch):
    import ovlab_runner
    import ovlab_benchctl.metric_runtime as metric_runtime
    data = tmp_path / "data"
    run_id = "benchmark_2026-07-30_15-18-22_1234abcd"
    run = _run(data / "runs", run_id)
    (run / "plan.json").write_text(json.dumps({"metadata": {}}))
    app = OvlabApplication(tmp_path, environment={"OVLAB_DATA_ROOT": str(data)})
    calls = []
    monkeypatch.setattr(metric_runtime, "recorded_selection", lambda *a, **k: object())
    monkeypatch.setattr(metric_runtime, "runtime_registry", lambda *a, **k: (object(), {}))
    for name in ("inspect_run", "verify_run", "recompute_run_metrics"):
        monkeypatch.setattr(ovlab_runner, name,
            lambda path, _name=name, **kwargs: calls.append((_name, path)) or {"run_id": run_id})
    app.inspect("1234abcd")
    app.verify("1234abcd")
    app.recompute_metrics("1234abcd")
    assert calls == [("inspect_run", run), ("verify_run", run), ("verify_run", run), ("recompute_run_metrics", run)]


def test_report_publish_always_exports_with_the_same_explicit_config(tmp_path, monkeypatch):
    from ovlab_benchctl import report_services
    app = OvlabApplication(tmp_path, environment={})
    calls = []
    def generate(run, config, **kwargs):
        calls.append(("html", run, config, kwargs.get("task_id")))
        return {"output": "/report"}
    monkeypatch.setattr(app, "report_generate", generate)
    class Service:
        def __init__(self, app): pass
        def publish_run(self, run, **kwargs):
            calls.append((kwargs["kind"], run, kwargs.get("config")))
            return {"name": run, "output": "/export"}
    monkeypatch.setattr(report_services, "ReportService", Service)
    reference = "module://external/report/default.yaml"
    result = app.report_publish("eval-1", reference, task_id="task-1")
    assert result["report"]["output"] == "/report"
    assert calls == [("html", "eval-1", reference, "task-1"), ("isolated", "eval-1", reference)]
    calls.clear()
    result = app.report_publish("eval-1", reference, report_enabled=False)
    assert result["report"] is None
    assert calls == [("isolated", "eval-1", reference)]


def test_report_output_is_owned_by_immutable_publisher(tmp_path):
    from ovlab_benchctl.errors import ConfigCompatibilityError
    app = OvlabApplication(tmp_path, environment={})
    with pytest.raises(ConfigCompatibilityError, match="publication namespace"):
        app.report_generate("run", output="/arbitrary/report.json")
