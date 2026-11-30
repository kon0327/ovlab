"""Independent methods prove generic dependency scheduling and aggregate replay."""
from dataclasses import replace
import hashlib
from types import SimpleNamespace

import pytest

from helpers.metric_traces import synthetic_trace
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_core.contracts import SignalAccess, TaskContext
from ovlab_metric_sdk.plugin import MetricDependency
from ovlab_metrics import (
    EpisodeMetricPlugin, MetricDescriptor, MetricEvaluator, MetricLevel, MetricRegistry,
    MetricRequirements, MetricResult, MetricScope, MetricStatus, OptimizationDirection,
    SignalRequirement, TaskMetricPlugin, canonical_config, config_hash,
)
from ovlab_metrics._helpers import available
from ovlab_metrics.errors import MetricRegistryError
from ovlab_metrics.execution import aggregate_task_metrics
from ovlab_runner import DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore
from ovlab_runner.configuration import RunConfigurationSnapshot
from ovlab_runner.connection import preflight_components
from ovlab_runner.errors import ConnectionError
from ovlab_runner.offline_metrics import recompute_run_metrics
from ovlab_runner.plan import MetricAvailabilityPolicy


def descriptor(metric_id, scopes):
    return MetricDescriptor(metric_id, metric_id, "Independent fixed oracle", "1", MetricLevel.SYSTEM,
        False, "count", OptimizationDirection.NONE, scopes)


class Count(EpisodeMetricPlugin):
    descriptor = descriptor("test.count", (MetricScope.EPISODE, MetricScope.TASK))
    default_config = {}

    def evaluate(self, trace, config):
        return available(self, trace, config, len(trace.executed_actions), samples=len(trace.executed_actions))


class Double(Count):
    descriptor = descriptor("test.double", (MetricScope.EPISODE, MetricScope.TASK))

    def evaluate_with_results(self, trace, config, results):
        assert len(results) == 1 and results[0].metric_id == "test.count"
        return available(self, trace, config, results[0].value * 2, samples=results[0].sample_count)


class Total(TaskMetricPlugin):
    descriptor = descriptor("test.total", (MetricScope.TASK,))
    default_config = {}

    def aggregate(self, context, results, config):
        value = sum(result.value for result in results)
        return MetricResult(self.descriptor.metric_id, "1", MetricScope.TASK, MetricStatus.AVAILABLE,
            value, "count", len(results), context.run_id, context.task_id, None, None, {},
            canonical_config(config), config_hash(config))


def registry(total=None):
    return MetricRegistry((Count(), Double(), total or Total()), dependencies={
        "test.double": (MetricDependency("test.count", "episode", "1"),),
        "test.total": (MetricDependency("test.double", "episode", "1"),),
    })


def test_independent_methods_use_explicit_scoped_dependencies():
    selected = registry()
    assert selected.ordered_ids(("test.total", "test.double", "test.count")) == (
        "test.count", "test.double", "test.total")
    trace = synthetic_trace()
    results = MetricEvaluator(selected).evaluate(trace)
    assert [(result.metric_id, result.value) for result in results] == [("test.count", 3), ("test.double", 6)]
    context = TaskContext(trace.episode_context.run_id, trace.episode_context.task_id, "suite", "task", 0)
    task_results = aggregate_task_metrics(selected, selected.ordered_ids(), context, results, {})
    assert task_results[-1].metric_id == "test.total" and task_results[-1].value == 6
    with pytest.raises(MetricRegistryError, match="explicitly selected"):
        selected.ordered_ids(("test.total",))


def test_wrong_dependency_version_scope_and_cycles_are_rejected():
    for dependency in (MetricDependency("test.count", "episode", "2"),
                       MetricDependency("test.count", "run", "1")):
        selected = registry()
        selected.dependencies = {"test.double": (dependency,)}
        with pytest.raises(MetricRegistryError, match="version|scope"):
            selected.ordered_ids()
    selected = registry()
    selected.dependencies = {"test.count": (MetricDependency("test.double", "episode", "1"),),
                             "test.double": (MetricDependency("test.count", "episode", "1"),)}
    with pytest.raises(MetricRegistryError, match="cycle"):
        selected.ordered_ids()


def test_required_aggregate_inherits_missing_signal_before_initialization():
    selected = registry()
    selected.resolve("test.count").requirements = MetricRequirements(signals=(
        SignalRequirement("missing.signal", "bool", (), (SignalAccess.EVALUATION_ONLY,)),))
    plan = runner_plan(enabled_metric_ids=selected.ordered_ids(), required_metric_ids=("test.total",),
                       unavailable_metric_policy=MetricAvailabilityPolicy.REQUIRE_SELECTED)
    benchmark, policy = TrackingBenchmark(), TrackingPolicy()
    with pytest.raises(ConnectionError, match="test.total"):
        preflight_components(plan, benchmark._initialize(plan.run_context),
            policy._initialize(plan.run_context), benchmark._list_tasks(), selected)


def test_recompute_compares_task_outputs_and_preserves_every_canonical_byte(tmp_path):
    selected = registry()
    plan = runner_plan(enabled_metric_ids=selected.ordered_ids(),
                       metric_configurations={key: {} for key in selected.ordered_ids()})
    runner = ExperimentRunner(plan, TrackingBenchmark(), TrackingPolicy(), FilesystemRunArtifactStore(tmp_path),
        metric_registry=selected, clock=DeterministicClock(), configuration_snapshot=RunConfigurationSnapshot(
            "kind: source\n", "scientific_config_hash: " + "a" * 64 + "\nexecution_config_hash: " + "b" * 64 + "\n",
            "a" * 64, "b" * 64))
    try:
        runner.connect()
        runner.run()
    finally:
        runner.close()
    run = FilesystemRunArtifactStore(tmp_path)._run_path(plan.run_context.run_id)
    digest = lambda: {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in run.rglob("*") if p.is_file()}
    before = digest()
    replay = recompute_run_metrics(run, registry=registry())
    assert replay["all_results_agree"] and replay["checked_scopes"] == ["episode", "task"]
    assert replay["task_count"] == 1 and replay["task_comparisons"][0]["agree"]

    class IncorrectTotal(Total):
        def aggregate(self, context, results, config):
            result = super().aggregate(context, results, config)
            return replace(result, value=result.value + 1)

    changed = recompute_run_metrics(run, registry=registry(IncorrectTotal()))
    assert all(item["agree"] for item in changed["comparisons"])
    assert not changed["all_results_agree"] and not changed["task_comparisons"][0]["agree"]
    assert before == digest()
