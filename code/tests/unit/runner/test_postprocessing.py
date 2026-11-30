"""Reporting lifecycle isolation regressions that remain dependency-light."""

import pytest

from helpers.metric_modules import standard_registry
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_runner import (
    DeterministicClock, ExperimentRunner,
    InMemoryRunArtifactStore, RunnerState,
)


class BrokenReporter:
    def __init__(self):
        self.calls = []
        self.failures = []

    def task_finalized(self, run_id, task_id):
        self.calls.append(("task", str(task_id)))
        raise RuntimeError("renderer exploded")

    def run_finalized(self, run_id, status):
        self.calls.append(("run", status))
        raise RuntimeError("renderer exploded")

    def record_failure(self, run_id, scope, exc):
        self.failures.append((scope, type(exc).__name__))


def test_reporting_failure_cannot_reclassify_or_interrupt_completed_run():
    store = InMemoryRunArtifactStore()
    reporter = BrokenReporter()
    runner = ExperimentRunner(
        runner_plan(), TrackingBenchmark(maximum_steps=3), TrackingPolicy(), store,
        clock=DeterministicClock(), postprocessor=reporter, postprocessor_failure_policy="warn",
        metric_registry=standard_registry(),
    )
    runner.connect()
    with pytest.warns(RuntimeWarning, match="without changing canonical benchmark status"):
        runner.run()
    assert runner.state is RunnerState.COMPLETED
    assert store.runs["runner-test"]["completed"]["status"] == "completed"
    assert reporter.calls == [("task", "mock-task-0"), ("run", "completed")]
    assert reporter.failures == [("task", "RuntimeError"), ("run", "RuntimeError")]
    assert store.write_order.index("task-metrics:mock-task-0") < store.write_order.index("manifest.completed")


def test_automatic_reporting_cannot_be_configured_to_reclassify_a_run():
    with pytest.raises(ValueError, match="failure_policy"):
        ExperimentRunner(
            runner_plan(), TrackingBenchmark(), TrackingPolicy(), InMemoryRunArtifactStore(),
            postprocessor_failure_policy="raise",
            metric_registry=standard_registry(),
        )


def test_selected_reporting_preserves_lifecycle_and_export_only(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ovlab_benchctl.report_services import SelectedRunReporter
    calls = []
    monkeypatch.setattr(SelectedRunReporter, "_run",
                        lambda self, run_id, isolated=False: calls.append((run_id, isolated)))
    settings = SimpleNamespace(enabled=True, on_task_finalize=True, on_run_finalize=True,
                               config="module://independent/report/default.yaml")
    reporter = SelectedRunReporter(None, settings, tmp_path)
    reporter.task_finalized("run-1", "task-1")
    reporter.run_finalized("run-1", "completed")
    reporter.run_finalized("run-2", "failed")
    assert calls == [("run-1", False), ("run-1", False), ("run-1", True), ("run-2", False)]
    calls.clear()
    settings.enabled = False
    reporter.task_finalized("run-3", "task-1")
    reporter.run_finalized("run-3", "completed")
    assert calls == [("run-3", True)]
