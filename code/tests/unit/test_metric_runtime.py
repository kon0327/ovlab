"""Worker provenance is verified before selected module runtime initialization.

The image metadata here is a test-owned unit fixture, not a Docker qualification.
Actual container identity/isolation is qualified separately through the CLI.
"""
from copy import deepcopy
from dataclasses import replace
import importlib.abc
import json
from pathlib import Path
import shutil
import sys

import pytest

from helpers.metric_traces import synthetic_trace
from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.metric_runtime import declaration_registry, recorded_selection, runtime_registry
from ovlab_benchctl.metric_selection import resolve_metric_selection
from ovlab_benchctl.module_artifacts import freeze_module_artifact
from ovlab_benchctl.module_catalog import load_module
from ovlab_metric_sdk.runtime import MetricRuntime
from ovlab_metric_sdk.plugin import MetricModuleCompatibilityError
from ovlab_core.contracts import EpisodeId, RunId, TaskContext, TaskId
from ovlab_metrics import (
    MetricDescriptor, MetricEvaluator, MetricLevel, MetricRegistry, MetricResult, MetricScope,
    MetricStatus, OptimizationDirection, TaskMetricPlugin, canonical_config, config_hash,
)

ROOT = Path(__file__).resolve().parents[3]
PROVIDER = "module:metric:example-metric/trace-length"
METRIC = "example.trace_length"


def _json(value):
    if hasattr(value, "items"):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return value


@pytest.fixture
def worker(tmp_path, monkeypatch):
    root = tmp_path / "host"
    source = tmp_path / "source"
    shutil.copytree(ROOT / "examples/module-extensions/metric-example", source,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build"))
    registry = root / "plugins/registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"schema_version": "ovlab.extensions/v1", "projects": {
        "example-metric": {"source": {"kind": "local", "path": str(source)}}}}))
    catalog = ExtensionCatalog(root, registry_path=registry)
    selection = resolve_metric_selection({"schema_version": "0.1.0", "kind": "metric_set", "id": "test",
        "metrics": {"count": {"config": "module://example-metric/default.yaml", "enabled": True, "required": True}}},
        root, catalog=catalog)
    artifacts = {purpose: freeze_module_artifact(catalog, [PROVIDER], tmp_path / "artifacts", purpose=purpose,
        configs=selection.normalized_config_documents()) for purpose in ("evaluation", "recompute")}
    execution = {"schema_version": "ovlab.metric-execution/v1", "module_hash": selection.module_hash}
    for purpose, artifact in artifacts.items():
        build = ("a" if purpose == "evaluation" else "b") * 64
        execution[purpose] = {"artifact_id": artifact.artifact_id, "artifact_sha256": artifact.sha256,
            "image_id": "sha256:" + ("c" if purpose == "evaluation" else "d") * 64,
            "image": f"ovlab-metric-execution:{purpose}-{build}", "base_image_id": "sha256:" + "e" * 64,
            "build_sha256": build}
    image_path = tmp_path / "current-image.json"
    monkeypatch.setattr("ovlab_benchctl.metric_runtime._IMAGE_METADATA", image_path)

    def image_for(purpose):
        row = execution[purpose]
        image_path.write_text(json.dumps({**row, "purpose": purpose}))

    plan = {"enabled_metric_ids": list(selection.enabled_metric_ids),
            "required_metric_ids": list(selection.required_metric_ids),
            "metric_configurations": _json(selection.configurations),
            "metadata": {"metric_bindings": selection.bindings(), "metric_lock": _json(selection.selected_lock),
                         "metric_module_hash": selection.module_hash, "metric_execution": execution}}
    return {"root": root, "source": source, "catalog": catalog, "selection": selection,
            "artifacts": artifacts, "execution": execution, "image_path": image_path,
            "image_for": image_for, "plan": plan}


def no_provider_code(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("provider code loaded before provenance validation")
    monkeypatch.setattr("ovlab_benchctl.metric_runtime.load_module", forbidden)


def environment(worker, purpose="evaluation"):
    return {"OVLAB_MODULE_ARTIFACT_ROOT": str(worker["artifacts"][purpose].path)}


def test_declaration_registry_never_constructs_runtime_or_imports_module_algorithms(worker, monkeypatch):
    class Reject(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(("example_metric.runtime", "ovlab_metrics_standard", "torch", "mujoco", "robosuite")):
                pytest.fail("algorithm/native import during declaration preflight: " + fullname)
    monkeypatch.setattr(sys, "meta_path", [Reject(), *sys.meta_path])
    no_provider_code(monkeypatch)
    registry = declaration_registry(worker["selection"])
    assert registry.ordered_ids() == (METRIC,)
    assert registry.resolve(METRIC).requirements.fields[0].field.value == "executed_actions"


def test_runtime_uses_exact_artifact_and_typed_config_with_recorded_json_parity(worker):
    worker["image_for"]("evaluation")
    shutil.rmtree(worker["source"])
    worker["root"].rename(worker["root"].with_name("removed-host"))
    registry, configurations = runtime_registry(worker["selection"], worker["root"],
        environment=environment(worker), execution=worker["execution"])
    result = MetricEvaluator(registry).evaluate(synthetic_trace(), configurations)[0]
    assert result.status is MetricStatus.AVAILABLE and result.value == 3.0
    assert canonical_config(configurations[METRIC]) == worker["selection"].configurations[METRIC]
    assert _json(result.metric_config) == {"multiplier": 1.0}


@pytest.mark.parametrize("failure,match", (
    ("missing_execution", "recorded image/artifact"),
    ("wrong_purpose", "artifact differs"),
    ("wrong_image", "image provenance"),
    ("different_selection", "scientific module selection"),
))
def test_worker_rejects_wrong_provenance_before_loading_any_provider(worker, monkeypatch, failure, match):
    worker["image_for"]("evaluation")
    execution = deepcopy(worker["execution"])
    purpose = "evaluation"
    if failure == "missing_execution":
        execution = None
    elif failure == "wrong_purpose":
        purpose = "recompute"
    elif failure == "wrong_image":
        worker["image_path"].write_text("{}")
    else:
        execution["module_hash"] = "f" * 64
    no_provider_code(monkeypatch)
    with pytest.raises(ConfigCompatibilityError, match=match):
        runtime_registry(worker["selection"], worker["root"], environment=environment(worker),
                         purpose=purpose, execution=execution)


def test_recorded_selection_replays_exact_provider_config_source_without_host_registry(worker):
    worker["image_for"]("recompute")
    shutil.rmtree(worker["source"])
    shutil.rmtree(worker["root"])
    selected = recorded_selection(worker["plan"], worker["root"], environment=environment(worker, "recompute"))
    assert selected.module_hash == worker["selection"].module_hash
    assert selected.bindings() == worker["selection"].bindings()
    registry, configs = runtime_registry(selected, worker["root"], purpose="recompute",
        environment=environment(worker, "recompute"), execution=worker["execution"])
    assert MetricEvaluator(registry).evaluate(synthetic_trace(), configs)[0].value == 3.0


@pytest.mark.parametrize("failure", ("missing_metadata", "wrong_artifact", "changed_config", "changed_source", "wrong_image"))
def test_replay_rejects_unrecorded_or_different_inputs_before_loading_provider(worker, monkeypatch, failure):
    worker["image_for"]("recompute")
    plan = deepcopy(worker["plan"])
    values = environment(worker, "recompute")
    if failure == "missing_metadata":
        plan["metadata"].pop("metric_lock")
    elif failure == "wrong_artifact":
        values = environment(worker, "evaluation")
    elif failure == "changed_config":
        plan["metadata"]["metric_bindings"][METRIC]["settings"]["multiplier"] = 2.0
    elif failure == "changed_source":
        plan["metadata"]["metric_lock"]["sources"]["example-metric/self"]["content_sha256"] = "f" * 64
    else:
        worker["image_path"].write_text("{}")
    no_provider_code(monkeypatch)
    with pytest.raises(ConfigCompatibilityError):
        recorded_selection(plan, worker["root"], environment=values)


def test_runtime_factory_cannot_change_normalized_scientific_configuration(worker, monkeypatch):
    worker["image_for"]("evaluation")
    # Inject the defect into the verified physical provider, after the loader's
    # deliberate host-to-artifact namespace handoff has recreated its control.
    from ovlab_benchctl import metric_runtime
    original_load = metric_runtime.load_module
    def defective_factory(catalog, reference, **kwargs):
        control = original_load(catalog, reference, **kwargs)
        create = control.create_runtime
        def altered(config):
            runtime = create(config)
            return MetricRuntime(runtime.plugin, replace(runtime.config, multiplier=9.0))
        monkeypatch.setattr(control, "create_runtime", altered)
        return control
    monkeypatch.setattr(metric_runtime, "load_module", defective_factory)
    with pytest.raises(ConfigCompatibilityError, match="changed its normalized scientific config"):
        runtime_registry(worker["selection"], worker["root"], environment=environment(worker),
                         execution=worker["execution"])


def test_claimed_execution_cannot_fall_back_to_unfrozen_host_sources(worker, monkeypatch):
    no_provider_code(monkeypatch)
    with pytest.raises(ConfigCompatibilityError, match="artifact"):
        runtime_registry(worker["selection"], worker["root"], environment={}, execution=worker["execution"])


def test_host_diagnostic_source_edit_after_resolution_is_rejected_before_provider_load(worker, monkeypatch):
    (worker["source"] / "README.md").write_text("edited source after scientific resolution\n")
    no_provider_code(monkeypatch)
    with pytest.raises(ConfigCompatibilityError, match="source identity changed"):
        runtime_registry(worker["selection"], worker["root"], environment={})


@pytest.mark.parametrize("contents", ("[]", "null", "not-json"))
def test_malformed_worker_image_metadata_is_an_actionable_provenance_error(worker, monkeypatch, contents):
    worker["image_path"].write_text(contents)
    no_provider_code(monkeypatch)
    with pytest.raises(ConfigCompatibilityError, match="image provenance"):
        recorded_selection(worker["plan"], worker["root"], environment=environment(worker, "recompute"))


@pytest.mark.parametrize("mutation", (
    {"metric_id": "other.metric"}, {"metric_version": "different"}, {"unit": "other-unit"},
    {"metric_config": {"multiplier": 99}}, {"metric_config_hash": "f" * 64}, {"sample_count": True},
    {"run_id": RunId("other-run")}, {"task_id": TaskId("other-task")},
    {"episode_id": EpisodeId("other-episode")}, {"scope": MetricScope.TASK},
))
def test_module_cannot_persist_results_under_another_method_or_configuration(worker, monkeypatch, mutation):
    worker["image_for"]("evaluation")
    registry, configs = runtime_registry(worker["selection"], worker["root"],
        environment=environment(worker), execution=worker["execution"])
    trace = synthetic_trace()
    correct = MetricEvaluator(registry).evaluate(trace, configs)[0]
    invalid = replace(correct, **mutation)
    monkeypatch.setattr(registry.resolve(METRIC), "evaluate_with_results", lambda *_: invalid)
    actual = MetricEvaluator(registry).evaluate(trace, configs)[0]
    assert actual.status is MetricStatus.ERROR and actual.metric_id == METRIC
    assert actual.metric_version == correct.metric_version and actual.unit == correct.unit
    assert actual.metric_config_hash == correct.metric_config_hash and actual.value is None
    with pytest.raises(ValueError, match="metric result identity"):
        MetricEvaluator(registry, strict=True).evaluate(trace, configs)


def test_runtime_implementation_class_must_produce_its_declared_scope(worker):
    control = load_module(worker["catalog"], PROVIDER)
    runtime = control.create_runtime({"multiplier": 1.0})
    runtime.plugin.descriptor = replace(runtime.plugin.descriptor, supported_scopes=(MetricScope.TASK,))
    definition = replace(control.describe(), scopes=("task",))
    with pytest.raises(MetricModuleCompatibilityError, match="episode|scope"):
        runtime.validate_definition(definition)


def test_invalid_task_outputs_are_explicit_errors_or_fail_required_aggregation():
    from ovlab_metrics.execution import aggregate_task_metrics
    class WrongTask(TaskMetricPlugin):
        descriptor = MetricDescriptor("example.aggregate", "Aggregate", "Fixture", "1", MetricLevel.SYSTEM,
            False, "count", OptimizationDirection.NONE, (MetricScope.TASK,))
        default_config = {}
        def aggregate(self, context, results, config):
            return MetricResult("another.metric", "1", MetricScope.TASK, MetricStatus.AVAILABLE,
                1.0, "count", 1, context.run_id, context.task_id, None, None, {}, {}, config_hash({}))
    plugin = WrongTask()
    registry = MetricRegistry((plugin,))
    trace = synthetic_trace()
    context = TaskContext(trace.episode_context.run_id, trace.episode_context.task_id, "suite", "task", 0)
    [result] = aggregate_task_metrics(registry, (plugin.descriptor.metric_id,), context, (), {})
    assert result.metric_id == plugin.descriptor.metric_id and result.status is MetricStatus.ERROR
    assert result.value is None and result.metric_config_hash == config_hash({})
    with pytest.raises(ValueError, match="metric result identity"):
        aggregate_task_metrics(registry, (plugin.descriptor.metric_id,), context, (), {},
                               required_metric_ids=(plugin.descriptor.metric_id,))


class FailingTask(TaskMetricPlugin):
    descriptor = MetricDescriptor("example.failure", "Failure", "Intentional method error", "1", MetricLevel.SYSTEM,
        False, "count", OptimizationDirection.NONE, (MetricScope.TASK,))
    default_config = {}

    def aggregate(self, context, results, config):
        return MetricResult(self.descriptor.metric_id, "1", MetricScope.TASK, MetricStatus.ERROR,
            None, "count", 0, context.run_id, context.task_id, None, "intentional failure", {}, {}, config_hash({}))


def test_required_task_error_status_is_a_failed_aggregation():
    from ovlab_metrics.execution import aggregate_task_metrics
    from ovlab_metrics.errors import MetricAggregationError
    registry = MetricRegistry((FailingTask(),))
    trace = synthetic_trace()
    context = TaskContext(trace.episode_context.run_id, trace.episode_context.task_id, "suite", "task", 0)
    with pytest.raises(MetricAggregationError, match="required.*metric|task.*error|aggregation"):
        aggregate_task_metrics(registry, ("example.failure",), context, (), {},
                               required_metric_ids=("example.failure",))


def test_optional_task_error_is_counted_in_the_canonical_run_manifest(tmp_path):
    from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
    from ovlab_runner import DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore
    from ovlab_runner.configuration import RunConfigurationSnapshot
    plan = runner_plan(enabled_metric_ids=("example.failure",), metric_configurations={"example.failure": {}})
    store = FilesystemRunArtifactStore(tmp_path)
    runner = ExperimentRunner(plan, TrackingBenchmark(), TrackingPolicy(), store,
        metric_registry=MetricRegistry((FailingTask(),)), clock=DeterministicClock(),
        configuration_snapshot=RunConfigurationSnapshot("kind: source\n",
            "scientific_config_hash: " + "a" * 64 + "\nexecution_config_hash: " + "b" * 64 + "\n",
            "a" * 64, "b" * 64))
    try:
        runner.connect()
        runner.run()
    finally:
        runner.close()
    manifest = json.loads((store._run_path(plan.run_context.run_id) / "manifest.completed.json").read_text())
    assert manifest["status"] == "completed" and manifest["metric_error_count"] == 1
