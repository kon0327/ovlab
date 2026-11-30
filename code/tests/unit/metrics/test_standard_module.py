"""The standard project obeys the same control/runtime boundary as external modules."""
from dataclasses import dataclass, replace
from enum import Enum
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType

import pytest

from helpers.metric_modules import PROJECT, ROOT, standard_control, standard_runtime
from ovlab_benchctl.strict_yaml import load
from ovlab_metric_sdk.plugin import MetricModuleCompatibilityError, MetricModuleValidationError, SignalRequirement
from ovlab_metrics import canonical_config, config_hash
from ovlab_metrics.errors import MetricValidationError


PROVIDERS = tuple(json.loads((PROJECT / "extension.json").read_text())["providers"])


@pytest.mark.parametrize("provider", PROVIDERS)
def test_every_provider_normalizes_owned_default_and_matches_runtime_contract(provider):
    document = load(PROJECT / "configs/metrics" / (provider + ".yaml"))
    control = standard_control(provider)
    assert document["provider"] == f"module:metric:metrics-standard/{provider}"
    normalized = control.normalize_config(document["settings"], "default")
    runtime = standard_runtime(provider, normalized)
    runtime.validate_definition(control.describe())
    assert canonical_config(runtime.config) == normalized
    assert config_hash(runtime.config) == config_hash(normalized)


def test_all_standard_control_headers_work_without_runtime_or_core_imports():
    paths = [str(ROOT / "code/packages/ovlab-metric-sdk/src"), str(PROJECT / "src")]
    script = r'''
import importlib.abc, sys
sys.path[:0] = PATHS
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy','torch','ovlab_core','ovlab_metrics','matplotlib','ovlab_benchctl'}:
            raise AssertionError('runtime dependency imported: ' + fullname)
sys.meta_path.insert(0, Reject())
from ovlab_metrics_standard import plugin
providers = PROVIDERS
assert len(providers) == 13
for provider in providers:
    control = getattr(plugin, provider.replace('-', '_'))
    definition = control.describe()
    assert definition.method_version == '1.0.0'
    assert isinstance(control.normalize_config({}, provider), dict)
assert not any(name.startswith('ovlab_metrics_standard.action') for name in sys.modules)
'''.replace("PATHS", repr(paths)).replace("PROVIDERS", repr(PROVIDERS))
    result = subprocess.run([sys.executable, "-I", "-S", "-c", script], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_default_set_keeps_existing_selection_and_scientific_settings():
    document = load(PROJECT / "configs/metric-set/default.yaml")
    selected = document["metrics"]
    assert len(selected) == 11
    assert "episode-length" not in selected and "control-frequency" not in selected
    assert {name for name, item in selected.items() if item["required"]} == {
        "task-success-rate", "action-smoothness-1", "action-smoothness-2",
    }
    noop = load(PROJECT / "configs/metrics/repeated-no-op-rate.yaml")["settings"]
    assert noop["norm_threshold"] == 0.01 and noop["minimum_consecutive_run_length"] == 5
    gripper = load(PROJECT / "configs/metrics/gripper-flicker-rate.yaml")["settings"]
    assert gripper["maximum_stable_interval"] == 3
    dependency, = standard_control("task-success-rate").describe().dependencies
    assert (dependency.metric_id, dependency.scope, dependency.method_version) == ("task.success", "episode", "1.0.0")


@pytest.mark.parametrize("provider,settings", [
    ("action-variance", {"action_source": "unknown"}),
    ("action-modification-rate", {"absolute_tolerance": True}),
    ("action-modification-rate", {"relative_tolerance": -1}),
    ("action-modification-rate", {"absolute_tolerance": float("inf")}),
    ("action-modification-rate", {"absolute_tolerance": 10 ** 1000}),
    ("repeated-no-op-rate", {"minimum_consecutive_run_length": True}),
    ("repeated-no-op-rate", {"minimum_consecutive_run_length": 1}),
    ("repeated-no-op-rate", {"action_indices": [0, 0]}),
    ("repeated-no-op-rate", {"action_indices": [True]}),
    ("repeated-no-op-rate", {"action_indices": [[0]]}),
    ("repeated-no-op-rate", {"minimum_consecutive_steps": 5}),
    ("gripper-flicker-rate", {"maximum_stable_interval": 0}),
    ("gripper-flicker-rate", {"deadband": float("nan")}),
    ("task-success-rate", {"aborted_policy_attributable": 1}),
    ("episode-length", {"inferred": True}),
])
def test_invalid_scientific_settings_are_rejected_by_control_before_runtime(provider, settings):
    with pytest.raises(MetricModuleValidationError):
        standard_control(provider).normalize_config(settings, "test config")


@pytest.mark.parametrize("changed", [
    {"trace_fields": ()},
    {"metric_level": "task"},
    {"is_failure_indicator": True},
])
def test_runtime_rejects_untruthful_static_requirements_or_taxonomy(changed):
    control = standard_control("action-variance")
    runtime = standard_runtime("action-variance")
    with pytest.raises(MetricModuleCompatibilityError):
        runtime.validate_definition(replace(control.describe(), **changed))
    declaration = control.describe()
    fields = tuple(replace(item, minimum_samples=3) if item.field == "executed_actions" else item for item in declaration.trace_fields)
    with pytest.raises(MetricModuleCompatibilityError, match="requirements differ"):
        runtime.validate_definition(replace(declaration, trace_fields=fields))


@pytest.mark.parametrize("signal", [
    SignalRequirement("safety.collision_event", "float32", (), ("evaluation_only", "privileged")),
    SignalRequirement("safety.collision_event", "bool", (1,), ("evaluation_only", "privileged")),
    SignalRequirement("safety.collision_event", "bool", (), ("policy_visible",)),
    SignalRequirement("safety.collision_event", "bool", (), ("evaluation_only", "privileged"), required=False),
])
def test_runtime_rejects_untruthful_signal_dtype_shape_access_or_required_status(signal):
    control = standard_control("collision-rate")
    runtime = standard_runtime("collision-rate")
    with pytest.raises(MetricModuleCompatibilityError, match="requirements differ"):
        runtime.validate_definition(replace(control.describe(), signals=(signal,)))


def test_runtime_rejects_malformed_canonical_taxonomy_and_requirement_objects():
    from ovlab_metrics import MetricRequirements

    control = standard_control("action-variance")
    runtime = standard_runtime("action-variance")
    runtime.plugin.descriptor = replace(runtime.plugin.descriptor, metric_level="system")
    with pytest.raises(MetricModuleCompatibilityError, match="invalid canonical taxonomy"):
        runtime.validate_definition(control.describe())
    runtime = standard_runtime("action-variance")
    runtime.plugin.requirements = MetricRequirements(fields=(object(),))
    with pytest.raises(MetricModuleCompatibilityError, match="requirement declaration is invalid"):
        runtime.validate_definition(control.describe())


def test_generic_config_codec_accepts_immutable_provider_data_and_keeps_legacy_hash():
    class Source(str, Enum):
        APPLIED = "applied"

    @dataclass(frozen=True)
    class Config:
        action_source: Source = Source.APPLIED

    encoded = Config()
    recorded = {"action_source": "applied"}
    assert canonical_config(encoded) == recorded
    assert config_hash(encoded) == config_hash(recorded)
    nested = MappingProxyType({"data": MappingProxyType({"indices": (0, 1)})})
    assert canonical_config(nested) == {"data": {"indices": [0, 1]}}
    for invalid in ({"bad": float("nan")}, {"bad": float("inf")}, {1: "bad"}, {"bad": object()}):
        with pytest.raises(MetricValidationError):
            canonical_config(invalid)
