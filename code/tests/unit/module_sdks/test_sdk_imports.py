"""Verify SDK import order and public names in clean Python interpreters."""
from pathlib import Path
import subprocess
import sys

import pytest


def _isolated(script, *, stdlib_only=True):
    packages = Path(__file__).resolve().parents[3] / "packages"
    paths = [str(packages / name / "src") for name in (
        "ovlab-core", "ovlab-benchmarks", "ovlab-policy-sdk", "ovlab-metric-sdk", "ovlab-report-sdk",
    )]
    script = f"import sys\nsys.path[:0] = {paths!r}\n" + script
    flags = ["-I", "-B", "-S"] if stdlib_only else ["-I", "-B"]
    result = subprocess.run([sys.executable, *flags, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_runtime_contracts_load_without_plugin_factories():
    _isolated("""
import ovlab_metric_sdk.runtime as metrics
import ovlab_report_sdk.runtime as reports
assert 'ovlab_metric_sdk.plugin' not in sys.modules
assert 'ovlab_report_sdk.plugin' not in sys.modules
from ovlab_metric_sdk.plugin import MetricDefinition, MetricModuleValidationError
from ovlab_report_sdk.plugin import ReportModuleValidationError
assert metrics.MetricDefinition is MetricDefinition
assert metrics.MetricModuleValidationError is MetricModuleValidationError
assert reports.ReportModuleValidationError is ReportModuleValidationError
""")


def test_quantized_payload_inspection_does_not_import_training():
    _isolated("""
from pathlib import Path
from tempfile import TemporaryDirectory
from ovlab_policy_sdk import affine_int4, symmetric_bf16
from ovlab_policy_sdk.training_errors import CheckpointBundleError
with TemporaryDirectory() as root:
    broken = Path(root) / 'truncated.safetensors'
    broken.write_bytes(b'bad')
    for codec in (affine_int4, symmetric_bf16):
        try:
            codec.inspect_payload(broken, {})
        except CheckpointBundleError:
            pass
        else:
            raise AssertionError('malformed checkpoint accepted')
assert 'ovlab_policy_sdk.training_support' not in sys.modules
assert 'ovlab_policy_sdk.quantization_module' not in sys.modules
from ovlab_policy_sdk import checkpoint_tensors, training_support
for name in ('inspect_safetensors', 'contiguous_payload_offset', 'safetensors_header', 'safetensors_fixed_sha256'):
    assert getattr(training_support, name) is getattr(checkpoint_tensors, name)
""")


@pytest.mark.parametrize("first, second", [("plugin", "catalog"), ("catalog", "plugin")])
def test_benchmark_control_and_catalog_have_independent_imports(first, second):
    _isolated(f"""
import ovlab_benchmarks.{first}
assert 'ovlab_benchmarks.{second}' not in sys.modules
from ovlab_benchmarks import catalog, plugin
assert plugin.TaskCatalog is catalog.TaskCatalog
assert plugin.BenchmarkPluginValidationError is catalog.BenchmarkPluginValidationError
assert plugin.create_benchmark_adapter is catalog.create_benchmark_adapter
""", stdlib_only=False)
