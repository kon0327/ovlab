"""Contracts at the external package boundary, independent of built-in modules."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ovlab_metric_sdk.plugin import (
    MetricDefinition, MetricDependency, MetricModule, MetricModuleValidationError,
    SignalRequirement, TraceFieldRequirement,
)
from ovlab_report_sdk.plugin import (
    AssetDefinition, ReportDefinition, ReportMetricRequirement, ReportModule,
    ReportModuleValidationError, ReportProfile,
)
from ovlab_report_sdk.runtime import CanonicalRunView, ReportFile, ReportOutput, ReportRequest


def metric(**overrides):
    return MetricDefinition(**{
        "metric_id": "example.steps", "method_version": "1", "display_name": "Steps",
        "description": "Recorded step count", "scopes": ("episode",), "unit": "steps",
        **overrides,
    })


def report(**overrides):
    return ReportDefinition(**{
        "report_id": "example", "display_name": "Example", "description": "Recorded results",
        "canonical_schemas": ("ovlab-report/1.0.0", "ovlab.training-run/v1"),
        "run_categories": ("evaluate", "train"), "profiles": (ReportProfile("summary", "Summary"),),
        **overrides,
    })


def test_control_imports_and_construction_without_runtime_dependencies():
    root = Path(__file__).resolve().parents[3]
    paths = [str(root / "packages" / name / "src") for name in ("ovlab-metric-sdk", "ovlab-report-sdk")]
    script = r'''
import sys
sys.path[:0] = PATHS
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'ovlab_core','ovlab_metrics','ovlab_runner','numpy','torch','matplotlib','PIL','jinja2'}:
            raise AssertionError('runtime dependency imported: ' + fullname)
sys.meta_path.insert(0, Block())
import ovlab_metric_sdk, ovlab_report_sdk
from ovlab_metric_sdk import MetricModule, MetricDefinition, SignalRequirement, MetricDependency
from ovlab_report_sdk import ReportModule, ReportDefinition, ReportProfile
MetricDefinition('toy.steps','1','Steps','Recorded steps',('episode',),'steps')
ReportDefinition('toy','Toy','Read results',('canonical/v1',),('evaluate','train'),(ReportProfile('summary','Summary'),))
assert MetricModule.api_version == ReportModule.api_version == '1'
assert 'ovlab_metric_sdk.runtime' not in sys.modules
assert 'ovlab_report_sdk.runtime' not in sys.modules
'''.replace("PATHS", repr(paths))
    result = subprocess.run([sys.executable, "-I", "-S", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_definition_freezes_config_schema_without_mutating_caller():
    schema = {"properties": {"scale": {"enum": [1, 2]}}}
    definition = metric(config_schema=schema)
    schema["properties"]["scale"]["enum"].append(3)
    assert definition.config_schema["properties"]["scale"]["enum"] == (1, 2)
    with pytest.raises(TypeError):
        definition.config_schema["properties"]["scale"] = 3
    with pytest.raises(FrozenInstanceError):
        definition.method_version = "2"
    other = report(config_schema={"enum": ["summary"]})
    with pytest.raises(TypeError):
        other.config_schema["new"] = True


@pytest.mark.parametrize("override", [
    {"metric_id": "../steps"}, {"scopes": ("unknown",)}, {"scopes": ("episode", "episode")},
    {"unit": None}, {"method_version": ""}, {"optimization_direction": "maximize"},
    {"config_schema": {"bad": float("nan")}}, {"config_schema": {1: "bad"}},
    {"scopes": None}, {"scopes": (["episode"],)}, {"signals": None},
    {"signals": ("wrong-type",)},
    {"trace_fields": (TraceFieldRequirement("executed_actions"), TraceFieldRequirement("executed_actions"))},
    {"dependencies": (MetricDependency("example.a", "episode", "1"), MetricDependency("example.a", "episode", "2"))},
])
def test_metric_rejects_invalid_or_ambiguous_declarations(override):
    with pytest.raises(MetricModuleValidationError):
        metric(**override)


def test_signal_requirements_capture_access_shape_and_required_status():
    requirement = SignalRequirement("safety.collision", "bool", (), ("evaluation_only",), required=False)
    assert requirement.shape == () and not requirement.required
    for kwargs in (
        {"shape": (True,)}, {"shape": (-1,)}, {"allowed_access": ("policy",)},
        {"allowed_access": ()}, {"required": 1}, {"dtype": ""},
    ):
        with pytest.raises(MetricModuleValidationError):
            replace(requirement, **kwargs)
    with pytest.raises(MetricModuleValidationError):
        TraceFieldRequirement("model_hidden_state")
    with pytest.raises(MetricModuleValidationError):
        TraceFieldRequirement("executed_actions", minimum_samples=True)
    with pytest.raises(MetricModuleValidationError):
        MetricDependency("example.a", "episode", "")


@pytest.mark.parametrize("override", [
    {"run_categories": ("eval",)}, {"run_categories": ("train", "train")},
    {"canonical_schemas": ()}, {"profiles": ()}, {"profiles": ("wrong",)},
    {"profiles": (ReportProfile("summary", "Summary"), ReportProfile("summary", "Other"))},
    {"output_kinds": "html"}, {"config_schema": {"bad": float("inf")}},
    {"profiles": None}, {"run_categories": None}, {"output_kinds": ("a/b",)},
])
def test_report_rejects_invalid_or_ambiguous_declarations(override):
    with pytest.raises(ReportModuleValidationError):
        report(**override)


def test_report_requirement_declares_exact_scientific_method_and_unit():
    requirement = ReportMetricRequirement("task.success", ("1",), "bool", required=False)
    assert requirement.method_versions == ("1",) and not requirement.required
    with pytest.raises(ReportModuleValidationError):
        replace(requirement, method_versions=())
    with pytest.raises(ReportModuleValidationError):
        replace(requirement, scopes=("unknown",))


@pytest.mark.parametrize("path", ["../escape", "/absolute", "a/../b", "./a", "a//b", "a\\b", "C:/a", ".", "a\x00b", "a\nb"])
def test_report_inventory_rejects_unsafe_paths(path):
    with pytest.raises(ReportModuleValidationError):
        ReportFile(path)
    with pytest.raises(ReportModuleValidationError):
        AssetDefinition(path, "a" * 64)


def run_view(tmp_path, **kwargs):
    root = tmp_path / "canonical"
    root.mkdir(exist_ok=True)
    return CanonicalRunView("evaluate", "run-1", "canonical/v1", root, {"run_id": "run-1"}, **kwargs)


def test_runtime_views_freeze_recorded_data_and_reject_input_escape(tmp_path):
    result = {"metric_id": "example.steps", "value": 2, "diagnostics": {"samples": [1, 2]}}
    view = run_view(tmp_path, metric_results=(result,))
    result["diagnostics"]["samples"].append(3)
    assert view.metric_results[0]["diagnostics"]["samples"] == (1, 2)
    (view.root / "trace.json").write_text("{}")
    assert view.read_bytes("trace.json") == b"{}"
    with pytest.raises(ReportModuleValidationError):
        view.read_bytes("../outside")
    outside = tmp_path / "outside.json"
    outside.write_text("secret")
    (view.root / "linked.json").symlink_to(outside)
    with pytest.raises(ReportModuleValidationError):
        view.read_bytes("linked.json")


def test_report_request_cannot_target_canonical_storage(tmp_path):
    view = run_view(tmp_path)
    with pytest.raises(ReportModuleValidationError):
        ReportRequest((view,), view.root, "summary")
    with pytest.raises(ReportModuleValidationError):
        ReportRequest((view,), tmp_path, "summary")
    staging = tmp_path / "staging"
    staging.mkdir()
    request = ReportRequest((view,), staging, "summary", {"colors": ["red"]})
    assert request.config["colors"] == ("red",)
    with pytest.raises(ReportModuleValidationError):
        replace(request, runs=(view, view))


def test_report_output_validates_inventory_missing_files_and_symlink_bounds(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "summary.json").write_text(json.dumps({"result": 1}))
    output = ReportOutput((ReportFile("summary.json", "application/json"),))
    assert output.validate_files(staging) == (staging / "summary.json",)
    with pytest.raises(ReportModuleValidationError):
        ReportOutput((ReportFile("missing"),)).validate_files(staging)
    with pytest.raises(ReportModuleValidationError):
        ReportOutput((ReportFile("summary.json"), ReportFile("summary.json")))
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (staging / "escape.json").symlink_to(outside)
    with pytest.raises(ReportModuleValidationError):
        ReportOutput((ReportFile("escape.json"),)).validate_files(staging)
    (staging / "alias.json").symlink_to(staging / "summary.json")
    with pytest.raises(ReportModuleValidationError):
        ReportOutput((ReportFile("summary.json"), ReportFile("alias.json"))).validate_files(staging)


def test_module_factory_hooks_are_required():
    with pytest.raises(TypeError):
        MetricModule()
    with pytest.raises(TypeError):
        ReportModule()


def test_runtime_factory_must_match_scientific_control_definition():
    from ovlab_metric_sdk.plugin import MetricModuleCompatibilityError
    from ovlab_metric_sdk.runtime import MetricRuntime
    from ovlab_metrics import EpisodeMetricPlugin, MetricDescriptor, MetricLevel, MetricScope, OptimizationDirection

    class Steps(EpisodeMetricPlugin):
        descriptor = MetricDescriptor("example.steps", "Steps", "Recorded step count", "1",
                                      MetricLevel.SYSTEM, False, "steps", OptimizationDirection.NONE,
                                      (MetricScope.EPISODE,))

        def evaluate(self, trace, config):
            raise AssertionError("definition validation must not execute the metric")

    runtime = MetricRuntime(Steps(), None)
    runtime.validate_definition(metric())
    for definition in (
        metric(method_version="2"), metric(unit="seconds"), metric(metric_id="other.id"),
        metric(scopes=("task",)), metric(optimization_direction="higher"),
    ):
        with pytest.raises(MetricModuleCompatibilityError, match="differ"):
            runtime.validate_definition(definition)
    with pytest.raises(MetricModuleValidationError):
        MetricRuntime(object(), None)


def test_run_scope_has_neutral_runtime_interface_and_existing_descriptor_authority():
    from ovlab_metric_sdk.runtime import MetricRuntime, RunMetricPlugin
    from ovlab_metrics import MetricDescriptor, MetricLevel, MetricScope, OptimizationDirection

    class RunSummary(RunMetricPlugin):
        descriptor = MetricDescriptor("example.run_summary", "Summary", "Aggregate declared results", "1",
                                      MetricLevel.SYSTEM, False, "steps", OptimizationDirection.NONE,
                                      (MetricScope.RUN,))

        def aggregate(self, run_context, metric_results, config):
            raise AssertionError("control validation must not aggregate results")

    with pytest.raises(TypeError):
        RunMetricPlugin()
    definition = metric(metric_id="example.run_summary", scopes=("run",),
                        dependencies=(MetricDependency("example.steps", "episode", "1"),))
    runtime = MetricRuntime(RunSummary(), None)
    runtime.validate_definition(definition)
