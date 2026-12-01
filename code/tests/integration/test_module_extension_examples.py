"""Independent module projects exercise the public SDK without core branches."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples/module-extensions"
CASES = (
    ("metric-example", "example-metric", "trace-length", "metric", "example_metric"),
    ("report-example", "example-report", "summary", "report", "example_report"),
)


def _copy_project(tmp_path, directory):
    destination = tmp_path / directory
    shutil.copytree(EXAMPLES / directory, destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build"))
    return destination


def _python(script, *args, extra_paths=()):
    paths = [str(path) for path in extra_paths]
    paths.extend(str(path) for parent in ("code/packages", "code/apps")
                 for path in (ROOT / parent).glob("*/src"))
    values = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", script, *map(str, args)],
                            env=values, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_example_control_hooks_do_not_import_runtime_dependencies():
    _python('''
import importlib.abc, sys
blocked = {"numpy", "torch", "ovlab_core", "ovlab_metrics", "ovlab_runner", "ovlab_benchctl"}
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked or fullname.endswith(".runtime"):
            raise AssertionError("runtime import: " + fullname)
sys.meta_path.insert(0, Reject())
from example_metric.plugin import plugin as metric
from example_report.plugin import plugin as report
assert metric.api_version == report.api_version == "1"
assert metric.describe().metric_id == "example.trace_length"
assert metric.normalize_config({"multiplier": 2}, "fixture") == {"multiplier": 2.0}
assert report.describe().output_kinds == ("json", "html", "isolated")
assert "ovlab-run/1.0.0" in report.describe().canonical_schemas
assert report.normalize_config({"title": "  A title  "}, "fixture")["title"] == "A title"
''', extra_paths=[EXAMPLES / case[0] / "src" for case in CASES])


@pytest.mark.parametrize("directory,project,provider,kind,package", CASES)
@pytest.mark.parametrize("source_kind", ("local", "git"))
def test_project_loads_independently_from_local_or_pinned_git(
        tmp_path, directory, project, provider, kind, package, source_kind):
    copied = _copy_project(tmp_path, directory)
    if source_kind == "git":
        for args in (("init",), ("add", "."),
                     ("-c", "user.name=OVLAB fixture", "-c", "user.email=fixture@localhost",
                      "commit", "-m", "Independent module fixture")):
            subprocess.run(["git", "-C", str(copied), *args], check=True, capture_output=True)
        commit = subprocess.run(["git", "-C", str(copied), "rev-parse", "HEAD"],
                                check=True, capture_output=True, text=True).stdout.strip()
        source = {"kind": "git", "url": copied.as_uri(), "commit": commit}
    else:
        source = {"kind": "local", "path": str(copied)}
    _python('''
import json, sys
from pathlib import Path
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_metric_sdk.plugin import MetricModule
from ovlab_report_sdk.plugin import ReportModule
root, project, provider, kind, package, source = sys.argv[1:]
catalog = ExtensionCatalog(root, document={"schema_version":"ovlab.extensions/v1", "projects": {
    project: {"source": json.loads(source)}}})
ref = f"module:{kind}:{project}/{provider}"
contract = MetricModule if kind == "metric" else ReportModule
control = catalog.load_provider(ref, expected_kind=kind, api_version=contract.api_version,
                                contract=contract, acquire=True)
assert isinstance(control, contract)
module = sys.modules[package + ".plugin"]
assert Path(module.__file__).is_relative_to(catalog.project_root(project))
assert catalog.config_path(f"module://{project}/default.yaml").is_file()
assert control.normalize_config({}, "fixture")
lock = catalog.snapshot(provider_refs=[ref]).lock
assert set(lock["projects"]) == {project}
assert set(lock["providers"]) == {ref}
''', tmp_path / "host", project, provider, kind, package, json.dumps(source))


def test_metric_runtime_uses_public_result_contract_and_normalized_config():
    _python('''
from helpers.metric_traces import synthetic_trace
from example_metric.plugin import plugin
from ovlab_metrics import MetricEvaluator, MetricRegistry, MetricStatus, canonical_config, config_hash
trace = synthetic_trace()
runtime = plugin.create_runtime({"multiplier": 2.5})
metric_id = plugin.describe().metric_id
evaluator = MetricEvaluator(MetricRegistry((runtime.plugin,)))
first = evaluator.evaluate(trace, {metric_id: runtime.config})[0]
second = evaluator.evaluate(trace, {metric_id: runtime.config})[0]
assert first == second
assert first.status is MetricStatus.AVAILABLE and first.value == 7.5 and first.sample_count == 3
assert first.metric_config == canonical_config(runtime.config) == {"multiplier": 2.5}
assert first.metric_config_hash == config_hash(runtime.config)
assert first.unit == plugin.describe().unit == "weighted_control_step"
''', extra_paths=(EXAMPLES / "metric-example/src", ROOT / "code/tests"))


@pytest.mark.parametrize("settings", ({"multiplier": True}, {"multiplier": 0},
                                    {"multiplier": float("inf")}, {"multiplier": 10**1000},
                                    {"unknown": 1}))
def test_metric_rejects_invalid_scientific_configuration(settings):
    _python('''
import json, sys
from example_metric.plugin import plugin
try: plugin.normalize_config(json.loads(sys.argv[1]), "fixture")
except ValueError: pass
else: raise AssertionError("invalid scientific config was accepted")
''', json.dumps(settings), extra_paths=(EXAMPLES / "metric-example/src",))


@pytest.mark.parametrize("output_kind", ("json", "html", "isolated"))
@pytest.mark.parametrize("scoped", (False, True))
def test_report_preserves_recorded_values_without_loading_metric_code(tmp_path, output_kind, scoped):
    canonical = tmp_path / "canonical"
    staging = tmp_path / "staging"
    canonical.mkdir()
    staging.mkdir()
    sentinel = canonical / "manifest.json"
    sentinel.write_text('{"status":"completed"}\n')
    before = sentinel.read_bytes()
    result = _python('''
import importlib.abc, json, sys
from pathlib import Path
blocked = {"example_metric", "ovlab_metrics", "numpy", "torch", "ovlab_runner", "ovlab_benchctl"}
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            raise AssertionError("metric/native runtime import: " + fullname)
sys.meta_path.insert(0, Reject())
from example_report.plugin import plugin
from ovlab_report_sdk.runtime import CanonicalRunView, ReportRequest
root, staging = map(Path, sys.argv[1:3])
output_kind, scoped = sys.argv[3], json.loads(sys.argv[4])
recorded = {"metric_id":"uninstalled.metric", "metric_version":"42", "status":"unavailable",
            "value":None, "reason":"optional signal absent", "metric_config":{"threshold":0.25},
            "task_id":"task-a"}
other = {**recorded, "task_id":"task-b"}
view = CanonicalRunView(category="evaluate", run_id="fixture-run", schema_version="ovlab-run/1.0.0",
                        root=root, manifest={"status":"completed"}, metric_results=(recorded,other))
request = ReportRequest(runs=(view,), staging=staging, profile_id="summary",
                        config={"title":"/Independent <script> & report"}, output_kinds=(output_kind,),
                        context={"selection":{"task_id":"task-a"}} if scoped else {})
output = plugin.render(request)
assert len(output.files) == (1 if output_kind == "json" else 2)
assert output.files[0].path == "summary.json"
summary = json.loads((staging / "summary.json").read_text())
assert summary["runs"][0]["metric_results"] == ([recorded] if scoped else [recorded,other])
assert summary["title"] == "/Independent <script> & report"
if output_kind != "json":
    page = (staging / "index.html").read_text()
    assert "<script>" not in page and "&lt;script&gt;" in page and "&amp;" in page
    assert 'href="summary.json"' in page
assert {item.path for item in output.files} == {p.name for p in staging.iterdir()}
print(json.dumps(summary))
''', canonical, staging, output_kind, json.dumps(scoped), extra_paths=(EXAMPLES / "report-example/src",))
    assert json.loads(result.stdout)["runs"][0]["run_id"] == "fixture-run"
    assert sentinel.read_bytes() == before
    assert {path.name for path in canonical.iterdir()} == {"manifest.json"}


@pytest.mark.parametrize("directory,project,provider,kind,package", CASES)
def test_each_example_builds_an_independent_wheel(tmp_path, directory, project, provider, kind, package):
    copied = _copy_project(tmp_path, directory)
    wheels = tmp_path / "wheels"
    result = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                             "--wheel-dir", str(wheels), str(copied)],
                            env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    [wheel] = wheels.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert f"{package}/plugin.py" in names and f"{package}/runtime.py" in names
    assert not any(name.startswith(("ovlab_", "example_benchmark/", "example_policy/")) for name in names
                   if not name.split("/", 1)[0].endswith((".dist-info", ".data")))

    prefix = f".data/data/share/ovlab/extensions/{project}/"
    for asset in ('extension.json', 'configs/default.yaml', 'pyproject.toml'):
        assert any(prefix + asset in name for name in names), asset
