"""Standard report SDK, recorded scientific evidence and generic publication."""

from dataclasses import replace
import csv
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest

from helpers.metric_modules import standard_registry
from helpers.contexts import make_run_context
from helpers.mock_specs import mock_action_spec
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from helpers.report_modules import ReportFixture, STANDARD_CONFIG, report_application, standard_selection
from ovlab_benchctl.application import OvlabApplication
from ovlab_core.contracts import ActionPrediction, ExecutedAction, PredictionId, StepId
from ovlab_metrics_standard.config import ActionSequenceMetricConfig, ActionSource
from ovlab_runner import (ArtifactError, DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore, RunConfigurationSnapshot)
from ovlab_runner.errors import ReportingRendererError
from ovlab_reports_standard.derived import _trace_view, build_report_model

REPOSITORY = Path(__file__).resolve().parents[3]


class _LocalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []

    def handle_starttag(self, tag, attributes):
        for name, value in attributes:
            if name in {"href", "src"} and value:
                self.references.append(value)


def _assert_isolated_page_covers_export(target, metadata):
    page = target / "index.html"
    markup = page.read_text(encoding="utf-8")
    parser = _LocalReferences()
    parser.feed(markup)
    references = set()
    for link in parser.references:
        parsed = urlsplit(link)
        assert not parsed.scheme and not parsed.netloc
        if not parsed.path:
            continue
        relative = unquote(parsed.path)
        destination = (target / relative).resolve()
        assert destination.is_relative_to(target.resolve())
        assert destination.is_file(), link
        references.add(relative)
    assert "metadata.json" in references
    for item in json.loads((target / "manifest.json").read_text())["files"]:
        if Path(item["path"]).suffix in {".png", ".pdf", ".csv", ".svg"}:
            assert item["path"] in references
    assert any(item["path"] == "index.html" for item in json.loads((target / "manifest.json").read_text())["files"])
    assert "fetch(" not in markup


def test_key_parameters_preserve_recorded_zero_and_mark_missing_values():
    from ovlab_reports_standard.key_parameters import evaluation_parameters, training_parameters

    plan = {"base_episode_seed": 0, "metadata": {"policy_configuration": {"runtime": {"quantization": "none"}}}}
    eval_groups = evaluation_parameters(plan, {}, {})
    evaluation = {item["label"]: item for group in eval_groups for item in group["items"]}
    assert evaluation["Base episode seed"]["value"] == 0
    assert evaluation["Configured quantization"]["value"] == "none"
    assert evaluation["Configured precision"] == {"label": "Configured precision", "value": None, "source": None}
    train_plan = {"scientific": {"profile": {"training": {"learning_rate": 0.000002, "seed": 0}}}}
    train_groups = training_parameters(train_plan, {}, {}, None)
    training = {item["label"]: item for group in train_groups for item in group["items"]}
    assert training["Learning rate"]["value"] == 0.000002
    assert training["Learning rate"]["source"] == "run/training-plan.json:scientific.profile.training.learning_rate"
    assert training["Training seed"]["value"] == 0
    assert training["Trainable parameters"]["value"] is None


def test_key_parameter_configuration_rejects_invalid_sources_and_stages():
    from ovlab_reports_standard.key_parameters import default_key_parameters, validate_key_parameters

    parameters = default_key_parameters("evaluate")
    parameters["groups"][0]["items"][0]["sources"][0]["source"] = "/etc/passwd"
    with pytest.raises(ArtifactError, match="source or dotted path"):
        validate_key_parameters(parameters, "evaluate")
    parameters = default_key_parameters("train")
    parameters["groups"][0]["stage"] = ["not-a-stage"]
    with pytest.raises(ArtifactError, match="supported stage"):
        validate_key_parameters(parameters, "train")


def test_trace_report_extracts_policy_allocator_vram_and_estimated_compute(tmp_path):
    performance = MappingProxyType({
        "schema_version": "ovlab.performance-telemetry/v1",
        "cuda_memory_after": MappingProxyType({
            "status": "available", "allocated_bytes": 1024 * 1024,
            "reserved_bytes": 2 * 1024 * 1024,
            "peak_allocated_bytes": 3 * 1024 * 1024,
            "peak_reserved_bytes": 4 * 1024 * 1024,
        }),
        "estimated_compute": MappingProxyType({
            "status": "available", "estimated_gflops": 12.5,
            "method": "test-estimator", "formula": "test", "qualification": "estimated",
        }),
    })
    action_spec = mock_action_spec()
    prediction = ActionPrediction(
        PredictionId("telemetry-prediction"), StepId("telemetry-step"),
        np.zeros((1, action_spec.dimension), dtype=action_spec.dtype), action_spec,
        timestamp_ns=1_000_000, inference_duration_ns=1_000_000, horizon=1,
        metadata={"runtime": {"performance": performance}},
    )
    executed = ExecutedAction(prediction.prediction_id, prediction.step_id, 0,
                              prediction.actions[0], prediction.actions[0], 1_000_001)
    trace = SimpleNamespace(executed_actions=(executed,), policy_predictions=(prediction,))
    view = _trace_view(tmp_path / "episode", trace)
    assert set(view["action_component_statistics"]) == {"tx", "ty", "gripper"}
    assert view["vram_allocated_mib"] == [1.0]
    assert view["vram_peak_reserved_mib"] == [4.0]
    assert view["estimated_gflops"] == [12.5]
    assert view["estimated_compute_identity"]["method"] == "test-estimator"


def test_interactive_eval_preserves_counts_records_hierarchy_and_integrity(tmp_path):
    runs, derived = tmp_path / "runs", tmp_path / "derived"
    run_id, source = _canonical_run(runs, name="interactive-eval", rollouts=2, alternating=True, maximum_steps=5)
    canonical_before = (source / "integrity.json").read_bytes()
    interactive_root = derived.parent / "interactive"
    interactive_root.mkdir(parents=True)
    interactive_root.chmod(0o2770)
    engine = ReportFixture(runs, derived)
    result = engine.generate(run_id)
    target = Path(result["output"])
    assert target.parent == derived / "html" / run_id
    assert target.stat().st_mode & 0o2000
    model = json.loads((target / "report.json").read_text())
    parameters = {item["label"]: item for group in model["key_parameters"] for item in group["items"]}
    assert parameters["Episodes per task"]["value"] == 2
    assert parameters["Episodes per task"]["source"] == "run/plan.json:rollout_count_per_task"
    assert parameters["Configured precision"]["value"] is None
    derived_html = Path(result["output"], "index.html").read_text()
    assert "Complete report evidence" in derived_html and "assets/dashboard.js" in derived_html
    assert model["counts"] == {"tasks": 1, "episodes": 2, "observations": 10,
        "predictions": 10, "predicted_actions": 10, "executed_actions": 10}
    episode = model["tasks"][0]["episodes"][0]
    row = episode["records"][0]
    assert row["input"]["step_id"] == row["output"]["step_id"]
    assert row["input"]["images"][0]["preview"].startswith("data:image/png;base64,")
    assert row["output"]["shape"] == [1, 3]
    assert row["output"]["actions"][0] == row["output"]["executed"][0]["requested"]
    assert row["output"]["raw_output"]["value"] == {"token_ids": [0]}
    task_html = next(target.glob("tasks/*/index.html")).read_text()
    assert '"index":4' not in task_html
    overview = (target / "index.html").read_text()
    assert '"index":4' not in overview
    assert "data:image/png;base64" not in overview
    episode_scripts = list(target.glob("data/episodes/*.js"))
    assert len(episode_scripts) == 2
    assert all('"index":4' in script.read_text() for script in episode_scripts)
    assert all("data:image/png;base64" in script.read_text() for script in episode_scripts)
    assert 'src="assets/dashboard.js"' in overview
    assert "http://" not in overview and "https://" not in overview
    assert engine.generate(run_id)["build_id"] == result["build_id"]
    assert engine.verify(run_id)["integrity"] == "verified"
    assert interactive_root.stat().st_mode & 0o7777 == 0o2770
    assert (source / "integrity.json").read_bytes() == canonical_before
    # Regeneration must not incorporate publication timestamps or durations into identity.
    import shutil
    shutil.rmtree(derived)
    rebuilt = engine.generate(run_id)
    assert rebuilt["build_id"] == result["build_id"]
    (target / "assets/dashboard.js").write_text("tampered")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        engine.verify(run_id)


def test_unified_eval_report_contains_full_derived_evidence_without_derived_tree(tmp_path):
    runs = tmp_path / "runs" / "exp-one" / "evaluate" / "model-a" / "task-a" / "ablation-1"
    run_id, source = _canonical_run(runs, name="unified-eval", rollouts=2, maximum_steps=3)
    root = tmp_path / "exports" / "exp-one" / "evaluate" / "model-a" / "task-a" / "ablation-1" / "interactive"
    engine = ReportFixture(runs, root)
    before = (source / "integrity.json").read_bytes()
    published = engine.generate(run_id)
    target = Path(published["output"])
    assert target.is_relative_to(root)
    assert not list((tmp_path / "exports").rglob("derived"))
    assert json.loads((target / "model.json").read_text())["charts"]
    assert json.loads((target / "model.json").read_text())["provenance"]["verification"] == "verified"
    overview = (target / "index.html").read_text()
    assert "Complete report evidence" in overview
    assert "Full HTML report" not in overview
    assert '"index":2' not in overview
    assert len(list(target.glob("data/episodes/*.js"))) == 2
    assert published["build_id"] == engine.generate(run_id)["build_id"]
    assert engine.verify(run_id)["integrity"] == "verified"
    assert before == (source / "integrity.json").read_bytes()
    (target / "model.json").write_text("{}")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        engine.verify(run_id)


def test_unified_task_report_verifies_from_latest_without_repeating_scope(tmp_path):
    runs = tmp_path / "runs" / "exp-one" / "evaluate" / "model-a"
    run_id, _ = _canonical_run(runs, name="unified-task", rollouts=1, maximum_steps=2)
    engine = ReportFixture(runs, tmp_path / "exports" / "exp-one" / "evaluate" / "model-a" / "interactive")
    generated = engine.generate(run_id, task_id="mock-task-0")
    model = json.loads((Path(generated["output"]) / "model.json").read_text())
    assert model["scope"] == "task"
    assert engine.verify(run_id)["build_id"] == generated["build_id"]
    assert engine.verify(run_id, build_id=generated["build_id"])["integrity"] == "verified"


def test_interactive_eval_chunk_alignment_and_script_escaping(tmp_path):
    from ovlab_reports_standard.interactive import build_eval_dashboard, _page

    run_id = _run_id("interactive-chunk")
    plan = runner_plan(run_context=make_run_context(run_id=run_id, seed=5))
    runner = ExperimentRunner(plan, TrackingBenchmark(maximum_steps=3), TrackingPolicy(horizon=2),
        FilesystemRunArtifactStore(tmp_path / "runs"), clock=DeterministicClock(), configuration_snapshot=_snapshot(),
        metric_registry=standard_registry())
    runner.connect(); runner.run()
    source = tmp_path / "runs" / run_id
    model = build_eval_dashboard(source, build_report_model(source))
    episode = model["tasks"][0]["episodes"][0]
    assert episode["counts"]["predicted_actions"] == episode["counts"]["predictions"] * 2
    for row in episode["records"]:
        for action in row["output"]["executed"]:
            assert action["requested"] == row["output"]["actions"][action["selected_chunk_index"]]
    model["tasks"][0]["instruction"] = '</script><script>alert("injected")</script>'
    page = _page(model, "", [], "index.html")
    assert '</script><script>alert("injected")' not in page
    assert "\\u003c/script\\u003e" in page


class AlternatingBenchmark(TrackingBenchmark):
    def _reset_episode(self, context):
        result = super()._reset_episode(context)
        self._terminal_outcome = "success" if context.rollout_index % 2 == 0 else "failure"
        return result


class InterruptedPolicy(TrackingPolicy):
    def _predict(self, observation):
        raise KeyboardInterrupt()


def _run_id(name):
    return f"{name}_2026-07-30_12-00-00_abcdef12"


def _snapshot():
    return RunConfigurationSnapshot(
        "schema_version: fixture\n",
        f"schema_version: fixture-resolved\nscientific_config_hash: {'a' * 64}\nexecution_config_hash: {'b' * 64}\n",
        "a" * 64, "b" * 64,
    )


def _canonical_run(
    root: Path, name="report-fixture", *, rollouts=1, alternating=False, requested=False,
    maximum_steps=3,
):
    run_id = _run_id(name)
    plan = runner_plan(
        run_context=make_run_context(run_id=run_id, seed=5),
        rollout_count_per_task=rollouts,
        enabled_metric_ids=(
            "task.success", "task.success_rate", "action.variance",
            "action.smoothness_1", "action.smoothness_2",
            "system.inference_latency", "failure.collision_rate",
        ),
        metric_configurations={
            metric_id: ActionSequenceMetricConfig(
                ActionSource.REQUESTED if requested else ActionSource.APPLIED
            )
            for metric_id in ("action.variance", "action.smoothness_1", "action.smoothness_2")
        },
        metadata={"experiment_id": name, "experiment_name": name, "experiment_tags": ("report",)},
    )
    benchmark_type = AlternatingBenchmark if alternating else TrackingBenchmark
    runner = ExperimentRunner(
        plan, benchmark_type(maximum_steps=maximum_steps), TrackingPolicy(), FilesystemRunArtifactStore(root),
        clock=DeterministicClock(), configuration_snapshot=_snapshot(),
        metric_registry=standard_registry(),
    )
    runner.connect(); runner.run()
    return run_id, root / run_id


def test_report_manifest_tampering_is_detected(tmp_path):
    runs, derived = tmp_path / "runs", tmp_path / "derived"
    run_id, _ = _canonical_run(runs, name="manifest-tamper")
    engine = ReportFixture(runs, derived)
    generated = engine.generate(run_id)
    manifest_path = Path(generated["output"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["created_at_utc"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="manifest payload checksum"):
        engine.verify(run_id, build_id=generated["derived_build_id"])


def test_report_verification_rejects_tampered_canonical_source(tmp_path):
    runs, derived = tmp_path / "runs", tmp_path / "derived"
    run_id, run_path = _canonical_run(runs, name="canonical-tamper")
    engine = ReportFixture(runs, derived)
    generated = engine.generate(run_id)
    plan = run_path / "plan.json"
    plan.write_bytes(plan.read_bytes() + b"tamper")
    with pytest.raises(Exception, match="checksum|integrity"):
        engine.verify(run_id, build_id=generated["derived_build_id"])


def test_multi_episode_denominator_mixed_success_and_n_less_than_two_stddev(tmp_path):
    run_id, run_path = _canonical_run(tmp_path / "runs", name="mixed", rollouts=2, alternating=True)
    model = build_report_model(run_path)
    outcome = model["tasks"][0]["outcome"]
    assert outcome["presentation"] == "success_rate"
    assert outcome["eligible_episode_count"] == 2
    assert outcome["successful_episode_count"] == 1
    assert outcome["non_success_episode_count"] == 1
    assert outcome["success_rate"] == 0.5
    single_id, single_path = _canonical_run(tmp_path / "runs", name="single")
    single = build_report_model(single_path)
    summaries = [metric["value"] for metric in single["tasks"][0]["metrics"] if isinstance(metric["value"], dict)]
    assert summaries and all(value["standard_deviation"] is None for value in summaries)
    assert all(value["standard_deviation_qualification"] == "unavailable for n < 2" for value in summaries)


def test_time_limit_is_visible_non_success_with_terminal_reason_table(tmp_path):
    runs = tmp_path / "runs"
    run_id = _run_id("time-limit")
    plan = runner_plan(
        run_context=make_run_context(run_id=run_id, seed=13),
        enabled_metric_ids=("task.success", "action.variance", "system.inference_latency"),
        metadata={"experiment_id": "time-limit"},
    )
    runner = ExperimentRunner(
        plan, TrackingBenchmark(maximum_steps=2, terminal_outcomes=("time_limit",)),
        TrackingPolicy(), FilesystemRunArtifactStore(runs), clock=DeterministicClock(),
        configuration_snapshot=_snapshot(),
        metric_registry=standard_registry(),
    )
    runner.connect(); runner.run()

    model = build_report_model(runs / run_id)
    outcome = model["outcome"]
    assert outcome["successful_episode_count"] == 0
    assert outcome["non_success_episode_count"] == 1
    assert outcome["failed_episode_count"] == 0
    assert outcome["terminal_status_counts"] == {"time_limit": 1}
    episode = model["tasks"][0]["episodes"][0]
    assert episode["terminal_status"] == "time_limit"
    assert episode["terminal_reason"] == (
        "maximum episode step limit reached before benchmark success (2/2 executed steps)"
    )

    generated = ReportFixture(runs, tmp_path / "derived").generate(run_id)
    root = Path(generated["output"])
    run_html = (root / "index.html").read_text(encoding="utf-8")
    task_html = next(root.glob("tasks/*/index.html")).read_text(encoding="utf-8")
    rendered = json.loads((root / "model.json").read_text())
    assert rendered["outcome"]["terminal_status_counts"] == {"time_limit": 1}
    assert rendered["tasks"][0]["episodes"][0]["terminal_reason"] == episode["terminal_reason"]
    assert "Complete report evidence" in run_html
    assert "assets/dashboard.js" in task_html


def test_failed_task_is_distinct_from_report_or_infrastructure_failure(tmp_path):
    runs = tmp_path / "runs"
    run_id = _run_id("task-failure")
    plan = runner_plan(
        run_context=make_run_context(run_id=run_id, seed=9),
        enabled_metric_ids=("task.success",), metadata={"experiment_id": "task-failure"},
    )
    runner = ExperimentRunner(
        plan, TrackingBenchmark(maximum_steps=2, terminal_outcomes=("failure",)),
        TrackingPolicy(), FilesystemRunArtifactStore(runs), clock=DeterministicClock(),
        configuration_snapshot=_snapshot(),
        metric_registry=standard_registry(),
    )
    runner.connect(); runner.run()
    model = build_report_model(runs / run_id)
    assert model["run"]["status"] == "completed"
    assert model["tasks"][0]["status"] == "failed"
    assert model["tasks"][0]["outcome"]["success"] is False
    generated = ReportFixture(runs, tmp_path / "derived").generate(run_id)
    html = next(Path(generated["output"]).glob("tasks/*/index.html")).read_text(encoding="utf-8")
    rendered = json.loads((Path(generated["output"]) / "model.json").read_text())
    assert rendered["tasks"][0]["outcome"]["success"] is False
    assert "reporting failure" not in html.lower()


def test_interrupted_partial_run_renders_available_evidence(tmp_path):
    runs = tmp_path / "runs"
    run_id = _run_id("interrupted")
    plan = runner_plan(
        run_context=make_run_context(run_id=run_id, seed=11),
        enabled_metric_ids=("task.success",), metadata={"experiment_id": "interrupted"},
    )
    runner = ExperimentRunner(
        plan, TrackingBenchmark(maximum_steps=3), InterruptedPolicy(),
        FilesystemRunArtifactStore(runs), clock=DeterministicClock(),
        configuration_snapshot=_snapshot(),
        metric_registry=standard_registry(),
    )
    runner.connect()
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    model = build_report_model(runs / run_id)
    assert model["run"]["status"] == "aborted"
    assert model["tasks"][0]["status"] == "interrupted"
    assert model["tasks"][0]["partial"] is True
    generated = ReportFixture(runs, tmp_path / "derived").generate(run_id)
    task_html = next(Path(generated["output"]).glob("tasks/*/index.html")).read_text(encoding="utf-8")
    rendered = json.loads((Path(generated["output"]) / "model.json").read_text())
    assert rendered["tasks"][0]["partial"] is True
    assert "assets/dashboard.js" in task_html


@pytest.fixture(params=("svg", "matplotlib"))
def figure_backend(request):
    if request.param == "matplotlib":
        pytest.importorskip("matplotlib", minversion="3.10")
    return request.param


def _assert_figure_backend(target, metadata, backend):
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["identity_inputs"]["config"]["figure_backend"] == backend
    assert metadata["figure_backend"] == backend
    assert any("compact SVG" in item for item in metadata["omitted_figures"]) == (backend == "svg")
    formats = {Path(item["path"]).suffix for item in manifest["files"]} & {".png", ".pdf", ".svg"}
    assert formats == ({".svg"} if backend == "svg" else {".png", ".pdf"})


def test_isolated_episode_and_run_exports_are_readable_atomic_units(tmp_path, figure_backend):
    runs, exports = tmp_path / "runs", tmp_path / "exports"
    run_id, _ = _canonical_run(runs, name="isolated", rollouts=2, alternating=True)
    model = build_report_model(runs / run_id)
    episode_id = model["tasks"][0]["episodes"][0]["episode_id"]
    engine = ReportFixture(runs, exports, settings={"figure_backend": figure_backend})

    episode_result = engine.generate_isolated(run_id, episode_id=episode_id)
    target = Path(episode_result["output"])
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert target.parent == exports / "isolated" / run_id
    assert metadata["export_type"] == "isolated"
    assert metadata["source"]["scope"] == "episode"
    assert metadata["source"]["episodes"] == [episode_id]
    _assert_figure_backend(target, metadata, figure_backend)
    _assert_isolated_page_covers_export(target, metadata)
    assert set(metadata) >= {"source", "experiment", "model", "checkpoint", "config", "template", "datetime"}
    assert len(list((target / "episodes/tables").glob("*__statistics.csv"))) == 1
    assert len(list((target / "episodes/tables").glob("*__timeseries.csv"))) == 1
    assert len(list((target / "episodes/tables").glob("*__action-metrics.csv"))) == 1
    figures = target / "episodes/figures"
    if figure_backend == "svg":
        assert list(figures.glob("*__actions-over-time.svg"))
        assert list(figures.glob("*__inference-latency.svg"))
    else:
        for extension in ("png", "pdf"):
            assert list(figures.glob(f"*__actions-over-time.{extension}"))
            assert list(figures.glob(f"*__action-metrics.{extension}"))
    assert not (target / "overview").exists()
    assert (target / "manifest.json").is_file() and not (target / "export.json").exists()

    run_result = engine.generate_isolated(run_id)
    target = Path(run_result["output"])
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["source"]["scope"] == "run"
    assert len(metadata["source"]["episodes"]) == 2
    _assert_figure_backend(target, metadata, figure_backend)
    _assert_isolated_page_covers_export(target, metadata)
    assert (target / "overview/tables/episode-summary.csv").is_file()
    assert (target / "overview/tables/descriptive-statistics.csv").is_file()
    assert (target / "overview/tables/metric-summary.csv").is_file()
    assert (target / "overview/tables/action-metrics-by-episode.csv").is_file()
    assert (target / "overview/tables/action-metrics-summary.csv").is_file()
    if figure_backend == "svg":
        assert (target / "overview/figures/episode-outcomes.svg").is_file()
    else:
        for name in ("success-by-task", "action-boxplots", "action-metrics-by-episode", "action-metrics-by-task"):
            assert (target / f"overview/figures/{name}.png").is_file()
            assert (target / f"overview/figures/{name}.pdf").is_file()
    with (target / "overview/tables/action-metrics-by-episode.csv").open(newline="") as stream:
        action_rows = list(csv.DictReader(stream))
    assert {row["metric_id"] for row in action_rows} == {
        "action.variance", "action.smoothness_1", "action.smoothness_2",
    }
    assert all(row["status"] == "available" for row in action_rows)
    with (target / "overview/tables/action-metrics-summary.csv").open(newline="") as stream:
        action_summary = list(csv.DictReader(stream))
    assert {row["scope"] for row in action_summary} == {"run", "task"}
    assert all(row["available_count"] == "2" for row in action_summary)
    statistics_text = (target / "overview/tables/descriptive-statistics.csv").read_text(encoding="utf-8")
    assert "scope" in statistics_text.splitlines()[0]
    assert any(line.startswith("run,") for line in statistics_text.splitlines()[1:])
    assert engine.verify("isolated", run_id)["integrity"] == "verified"

    page = target / "index.html"
    original_page = page.read_bytes()
    page.write_bytes(original_page + b"tamper")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        engine.verify("isolated", run_id)
    page.write_bytes(original_page)
    table = target / "overview/tables/episode-summary.csv"
    table.write_bytes(table.read_bytes() + b"tamper")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        engine.verify("isolated", run_id)


def test_action_metric_exports_preserve_unavailable_status_and_reason(tmp_path):
    runs, exports = tmp_path / "runs", tmp_path / "exports"
    run_id, _ = _canonical_run(runs, name="short-action", maximum_steps=1)
    generated = ReportFixture(runs, exports).generate_isolated(run_id)
    table = next((Path(generated["output"]) / "episodes/tables").glob("*__action-metrics.csv"))
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["metric_id"] for row in rows} == {
        "action.variance", "action.smoothness_1", "action.smoothness_2",
    }
    assert all(row["status"] == "insufficient_data" for row in rows)
    assert all(row["value"] == "" for row in rows)
    assert all(row["reason"] for row in rows)
    summary = Path(generated["output"]) / "overview/tables/action-metrics-summary.csv"
    with summary.open(newline="") as stream:
        summary_rows = list(csv.DictReader(stream))
    assert all(row["available_count"] == "0" for row in summary_rows)
    assert all(row["insufficient_data_count"] == "1" for row in summary_rows)
    assert all(row["unavailable_count"] == "0" for row in summary_rows)


def test_export_verification_rechecks_complete_canonical_source(tmp_path):
    runs = tmp_path / "runs"
    run_id, run_path = _canonical_run(runs, name="export-source-tamper")
    engine = ReportFixture(runs, tmp_path / "exports")
    engine.generate_isolated(run_id)
    trace = next(run_path.glob("tasks/*/episodes/*/trace.json"))
    trace.write_bytes(trace.read_bytes() + b"\n")
    with pytest.raises(ArtifactError, match="checksum|integrity"):
        engine.verify("isolated", run_id)


def test_external_publish_can_skip_html_but_keeps_isolated_export_and_read_only_source(tmp_path):
    data = tmp_path / "data"
    run_id, run_path = _canonical_run(data / "runs", name="external-publish")
    before = (run_path / "integrity.json").read_bytes()
    app = OvlabApplication(REPOSITORY, environment={
        "OVLAB_REPORT_CONFIG": STANDARD_CONFIG,
        "OVLAB_DATA_ROOT": str(data),
        "OVLAB_RUNS_ROOT": str(data / "runs"),
        "OVLAB_EXPORTS_ROOT": str(data / "exports"),
    })

    result = app.report_publish(run_id, report_enabled=False)

    assert result["report"] is None
    assert result["isolated_export"]["integrity"] == "verified"
    assert not (data / "exports/evaluate/derived").exists()
    assert (run_path / "integrity.json").read_bytes() == before


def test_standard_report_preserves_full_sample_statistics_and_chart_methods(tmp_path):
    from ovlab_reports_standard.derived import _chart_svg

    run_id, source = _canonical_run(tmp_path / "runs")
    result = ReportFixture(source.parent, tmp_path / "reports").generate(run_id)
    model = json.loads((Path(result["output"]) / "model.json").read_text())
    task = model["tasks"][0]
    assert task["outcome"] == {
        "eligible_episode_count": 1, "successful_episode_count": 1,
        "failed_episode_count": 0, "interrupted_or_invalid_episode_count": 0,
        "non_success_episode_count": 0, "terminal_status_counts": {"success": 1},
        "missing_episode_count": 0,
        "denominator_semantics": "all finalized episodes; missing episodes are displayed separately and never silently excluded",
        "presentation": "binary_success", "success": True, "success_rate": None,
    }
    charts = {chart["builder"]: chart for chart in model["charts"]}
    assert {name: chart["builder_version"] for name, chart in charts.items()} == {
        "action_timeseries": "1.2.0", "latency_distribution": "1.2.0",
        "episode_outcomes": "1.2.0", "vram_timeseries": "1.1.0",
        "estimated_compute_timeseries": "1.1.0",
    }
    action = charts["action_timeseries"]["statistics"]
    assert action["schema_version"] == "ovlab.descriptive-statistics/v1"
    assert "full canonical trace" in action["source"]
    assert {row["series"] for row in action["rows"]} == {"tx", "ty", "gripper"}
    assert all(row["n"] == task["episodes"][0]["trace_view"]["action_sample_count"] for row in action["rows"])
    assert all(row["non_finite_count"] == 0 for row in action["rows"])
    assert all(row["sample_standard_deviation"] is not None for row in action["rows"])
    outcome = charts["episode_outcomes"]["statistics"]["rows"][0]
    assert outcome["n"] == 1 and outcome["mean"] == 1.0 and outcome["sample_standard_deviation"] is None
    assert all(metric["canonical_metric_ref"]["metric_id"] == metric["metric_id"] for metric in task["metrics"])
    unavailable = [metric for metric in task["metrics"] if metric["status"] != "available"]
    assert unavailable and all(metric["value"] is None for metric in unavailable)
    action_svg = _chart_svg("action_components", "action_timeseries", model)
    assert "Ordered control sample" in action_svg
    assert "Applied action (normalized command)" in action_svg
    assert 'id="interaction"' in action_svg and "<![CDATA[" in action_svg
    assert "wheel: zoom" in action_svg and "drag: pan" in action_svg and "double-click: reset" in action_svg
    latency_svg = _chart_svg("inference_latency", "latency_distribution", model)
    assert "Ordered prediction sample" in latency_svg and "Policy inference latency (ms)" in latency_svg
    outcome_svg = _chart_svg("episode_outcomes", "episode_outcomes", model)
    assert "Episode index" in outcome_svg and "Outcome (0=failure, 1=success)" in outcome_svg


def test_report_owned_key_parameters_are_explicit_and_change_derived_identity(tmp_path):
    from ovlab_reports_standard.key_parameters import default_key_parameters

    run_id, _ = _canonical_run(tmp_path / "runs", rollouts=2)
    parameters = default_key_parameters("evaluate")
    group = next(group for group in parameters["groups"] if group["stage"] == "representation")
    parameters["groups"] = [group]
    group["items"] = [group["items"][0]]
    group["items"][0]["label"] = "Configured rollout count"
    settings = {"presentation": {"key_parameters": parameters}}
    publisher = ReportFixture(tmp_path / "runs", tmp_path / "reports", settings=settings)
    first = publisher.generate(run_id)
    model = json.loads((Path(first["output"]) / "model.json").read_text())
    assert model["key_parameters"] == [{"title": group["title"], "stage": "representation", "items": [{
        "label": "Configured rollout count", "value": 2, "source": "run/plan.json:rollout_count_per_task",
    }]}]
    group["items"][0]["label"] = "Episodes"
    assert publisher.generate(run_id)["build_id"] != first["build_id"]


def test_new_build_preserves_previous_output_permissions_and_verifies_without_renderer(tmp_path, monkeypatch):
    from ovlab_reports_standard.plugin import plugin

    run_id, _ = _canonical_run(tmp_path / "runs")
    reports = ReportFixture(tmp_path / "runs", tmp_path / "reports")
    first = reports.generate(run_id)
    old = Path(first["output"])
    old.chmod(0o550)
    try:
        reports.settings["presentation"] = {"sections": ["overview", "provenance"]}
        second = reports.generate(run_id)
        assert second["build_id"] != first["build_id"]
        assert old.stat().st_mode & 0o7777 == 0o550
        def forbidden(*args, **kwargs): pytest.fail("verification called renderer")
        monkeypatch.setattr(plugin, "render", forbidden)
        assert reports.verify(run_id, build_id=first["build_id"])["integrity"] == "verified"
    finally:
        old.chmod(0o2770)


def test_standard_report_rejects_unknown_template_and_executable_builder():
    from ovlab_report_sdk.plugin import ReportModuleValidationError
    from ovlab_reports_standard.plugin import plugin

    for presentation in ({"template": "../../secrets"},
                         {"charts": [{"id": "unsafe", "builder": "python_eval"}]}):
        with pytest.raises(ReportModuleValidationError):
            plugin.normalize_config({"presentation": presentation}, "report")


def test_grouped_explicit_reports_preserve_tables_figures_and_stable_order(tmp_path, figure_backend):
    runs = tmp_path / "runs"
    first, _ = _canonical_run(runs, name="group-one", rollouts=2, alternating=True)
    second, _ = _canonical_run(runs, name="group-two", rollouts=2, alternating=True)
    publisher = ReportFixture(runs, tmp_path / "exports", settings={"figure_backend": figure_backend})
    generated = publisher.generate_grouped("comparison", run_ids=[second, first])
    target = Path(generated["output"])
    metadata = json.loads((target / "metadata.json").read_text())
    assert metadata["source"]["runs"] == sorted([first, second])
    assert metadata["source"]["selection"]["mode"] == "manual"
    _assert_figure_backend(target, metadata, figure_backend)
    for table in ("run-summary", "episode-summary", "descriptive-statistics", "metric-summary",
                  "action-metrics-by-episode", "action-metrics-summary"):
        assert (target / f"tables/{table}.csv").is_file()
    if figure_backend == "svg":
        assert len(list((target / "figures").glob("*__episode-outcomes.svg"))) == 2
    else:
        for name in ("success-comparison", "task-success-heatmap", "inference-latency-boxplots",
                     "inference-latency-ecdf", "success-latency-pareto", "terminal-outcome-composition",
                     "action-metrics-by-run", "action-metrics-by-model"):
            assert (target / f"figures/{name}.png").is_file()
            assert (target / f"figures/{name}.pdf").is_file()
    with (target / "tables/action-metrics-summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["scope"] for row in rows} == {"run", "model", "group"}
    assert {row["metric_id"] for row in rows} == {"action.variance", "action.smoothness_1", "action.smoothness_2"}
    assert publisher.generate_grouped("comparison", run_ids=[first, second])["build_id"] == generated["build_id"]
    assert publisher.verify("grouped", "comparison")["integrity"] == "verified"


def test_standalone_comparison_rejects_different_scientific_metric_config(tmp_path):
    runs = tmp_path / "runs"
    first, _ = _canonical_run(runs, name="applied")
    second, _ = _canonical_run(runs, name="requested", requested=True)
    reports = ReportFixture(runs, tmp_path / "exports", settings={"comparison_mode": "standalone"})
    with pytest.raises(ReportingRendererError, match="incompatible metric"):
        reports.generate_grouped("incompatible", run_ids=[first, second])


def test_selected_runner_report_lifecycle_retains_partial_and_final_publications(tmp_path):
    from ovlab_benchctl.models import ReportingSettings
    from ovlab_benchctl.report_services import SelectedRunReporter

    runs = tmp_path / "runs"
    run_id = _run_id("automatic")
    plan = runner_plan(run_context=make_run_context(run_id=run_id, seed=7),
                       enabled_metric_ids=("task.success",), metadata={"experiment_id": "automatic"})
    app = report_application(tmp_path)
    reporter = SelectedRunReporter(app, ReportingSettings(config=STANDARD_CONFIG), runs)
    runner = ExperimentRunner(plan, TrackingBenchmark(maximum_steps=2), TrackingPolicy(),
        FilesystemRunArtifactStore(runs), clock=DeterministicClock(), postprocessor=reporter,
        configuration_snapshot=_snapshot(), metric_registry=standard_registry())
    runner.connect(); runner.run()
    manifests = [json.loads(path.read_text()) for path in (tmp_path / "exports/evaluate/html" / run_id).glob("*/manifest.json")]
    finalized = {any(row["path"] == "manifest.completed.json"
                     for row in item["identity_inputs"]["canonical_sources"][0]["files"]) for item in manifests}
    assert finalized == {False, True}
    assert (runs / run_id / "manifest.completed.json").is_file()
    assert list((tmp_path / "exports/evaluate/isolated" / run_id).glob("*/manifest.json"))


def test_reporting_failure_receipt_does_not_modify_canonical_run(tmp_path):
    from ovlab_benchctl.models import ReportingSettings
    from ovlab_benchctl.report_services import SelectedRunReporter

    run_id, source = _canonical_run(tmp_path / "runs")
    before = (source / "integrity.json").read_bytes()
    reporter = SelectedRunReporter(report_application(tmp_path), ReportingSettings(config=STANDARD_CONFIG), source.parent)
    reporter.record_failure(run_id, "task", RuntimeError("template failure"))
    document = json.loads((tmp_path / "exports/postprocessing-errors" / run_id / "task.json").read_text())
    assert document["canonical_status_authoritative"] is True and document["error"] == "RuntimeError"
    assert (source / "integrity.json").read_bytes() == before


def test_public_cli_report_export_and_renderer_free_verify(tmp_path):
    runs = tmp_path / "runs"
    first, source = _canonical_run(runs, name="cli-one")
    second, _ = _canonical_run(runs, name="cli-two")
    before = (source / "integrity.json").read_bytes()
    environment = {**os.environ, "OVLAB_PYTHON": sys.executable,
        "OVLAB_DATA_ROOT": str(tmp_path), "OVLAB_REPORTING_RUNTIME": "host",
        "OVLAB_REPORT_CONFIG": STANDARD_CONFIG, "MPLCONFIGDIR": str(tmp_path / "mpl")}

    def invoke(*arguments, verify_without_provider=False):
        env = {**environment}
        if verify_without_provider:
            env["OVLAB_REPORT_CONFIG"] = "module://unavailable-provider/never.yaml"
        completed = subprocess.run([str(REPOSITORY / "ovlab"), *arguments, "--json"],
            cwd=REPOSITORY, env=env, text=True, capture_output=True, check=False)
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return json.loads(completed.stdout)["result"]

    assert any(item["id"] == "standard" for item in invoke("report", "profiles")["profiles"])
    published = invoke("report", "publish", first, "--config", STANDARD_CONFIG)
    result = published["report"]
    assert published["isolated_export"]["integrity"] == "verified"
    assert Path(result["output"]).is_relative_to(tmp_path / "exports/evaluate/html")
    assert invoke("report", "verify", first, "--build", result["build_id"],
                  verify_without_provider=True)["integrity"] == "verified"
    scoped = invoke("report", "publish", first, "--task", "mock-task-0")
    model = json.loads((Path(scoped["report"]["output"]) / "model.json").read_text())
    assert model["scope"] == "task"
    disabled = invoke("report", "publish", first, "--report-enabled", "false")
    assert disabled["report"] is None and disabled["isolated_export"]["integrity"] == "verified"
    isolated = invoke("export", "isolated", first)
    assert Path(isolated["output"]).parent == tmp_path / "exports/evaluate/isolated" / first
    assert invoke("export", "verify", first, "--kind", "isolated", verify_without_provider=True)["integrity"] == "verified"
    grouped = invoke("export", "grouped", "cli-group", first, second)
    assert Path(grouped["output"]).parent == tmp_path / "exports/evaluate/grouped/cli-group"
    assert invoke("export", "verify", "cli-group", "--kind", "grouped", verify_without_provider=True)["integrity"] == "verified"
    assert (source / "integrity.json").read_bytes() == before
