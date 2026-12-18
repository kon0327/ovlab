"""Independent standard presentation over immutable recorded evaluation/training."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from helpers.contexts import make_run_context
from helpers.metric_modules import standard_registry
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_artifacts import freeze_module_artifact
from ovlab_benchctl.module_catalog import load_module, load_module_config
from ovlab_report_sdk.plugin import ReportModuleCompatibilityError, ReportModuleValidationError
from ovlab_report_sdk.runtime import ReportRequest
from ovlab_runner import DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore, RunConfigurationSnapshot
from ovlab_runner.canonical_readers import file_inventory, open_evaluation_run, open_training_run

ROOT = Path(__file__).resolve().parents[4]
PROJECT = ROOT / "modules/reports-standard"
PROVIDER = "module:report:reports-standard/standard"


def _catalog(project=PROJECT):
    return ExtensionCatalog(ROOT, document={"schema_version": "ovlab.extensions/v1", "projects": {
        "reports-standard": {"source": {"kind": "local", "path": str(project)}}}})


def _module():
    return load_module(_catalog(), PROVIDER, expected_kind="report")


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _evaluation(root, run_id="report-evaluation", *, rollouts=2):
    plan = runner_plan(
        run_context=make_run_context(run_id=run_id, seed=5), rollout_count_per_task=rollouts,
        enabled_metric_ids=("task.success", "task.success_rate", "action.variance", "system.inference_latency"),
        metadata={"experiment_id": run_id, "experiment_name": '<script>alert("fixture")</script>'},
    )
    snapshot = RunConfigurationSnapshot(
        "schema_version: fixture\n",
        f"schema_version: fixture\nscientific_config_hash: {'a' * 64}\nexecution_config_hash: {'b' * 64}\n",
        "a" * 64, "b" * 64,
    )
    runner = ExperimentRunner(plan, TrackingBenchmark(maximum_steps=3), TrackingPolicy(),
        FilesystemRunArtifactStore(root), clock=DeterministicClock(),
        configuration_snapshot=snapshot, metric_registry=standard_registry())
    runner.connect()
    runner.run()
    from ovlab_runner.artifacts.layout import run_key
    source = root / run_key(run_id)
    _write_json(source / "metrics.run.json", [{
        "metric_id": "external.custom_run", "metric_version": "4.2", "metric_config_hash": "c" * 64,
        "scope": "run", "unit": "widgets", "value": 0, "status": "available", "sample_count": 2,
        "reason": None, "task_id": None, "episode_id": None,
    }])
    from ovlab_runner.reporting import integrity_document
    _write_json(source / "integrity.json", integrity_document(source))
    return source


def _training(root, run_id="report-training", *, dataset="dataset-a", objective="tokens"):
    run = root / run_id
    run.mkdir(parents=True)
    _write_json(run / "training-plan.json", {"scientific": {
        "profile": {"id": "training-fixture", "dataset": {"ref": dataset, "tasks": ["task-a"]}},
        "dataset": {"dataset_id": dataset}, "training": {"objective": objective},
    }})
    _write_json(run / "result.json", {"schema_version": "ovlab.training-result/v1", "run_id": run_id,
        "status": "completed", "peak_vram_bytes": 5000, "peak_reserved_vram_bytes": 6000,
        "performance": {"parameter_counts": {"total": 1000, "trainable": 100, "frozen": 900,
                                                  "adapter": 100, "trainable_adapter": 100}}})
    rows = [{"global_step": step, "training_loss": 1.0 / step, "step_duration_ms": 10.0 * step,
             "gpu_memory_allocated_bytes": 1024 * 1024 * step,
             "gpu_memory_reserved_bytes": 2 * 1024 * 1024 * step,
             "estimated_gflops": 5.0 * step} for step in (1, 2)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    files = [{"path": path.name, "size": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(run.iterdir())]
    _write_json(run / "manifest.json", {"schema_version": "ovlab.training-run/v1", "run_id": run_id,
        "status": "completed", "scientific_training_id": "training-abc", "execution_plan_id": "execution-def",
        "checkpoint_id": "checkpoint-123", "files": files})
    return run


def _render(module, stage, views, *, kind="html", config=None):
    stage.mkdir(parents=True)
    output = module.render(ReportRequest(tuple(views), stage, "standard", config or {}, (kind,)))
    assert set(output.validate_files(stage)) == {path for path in stage.rglob("*") if path.is_file()}
    assert not (stage / "manifest.json").exists()
    assert not list(stage.rglob("latest.json"))
    return output


def test_selected_control_configs_and_optional_contracts_are_independent():
    module = _module()
    definition = module.describe()
    assert definition.output_kinds == ("html", "isolated", "grouped", "overview")
    assert len(definition.metric_requirements) == 13
    assert all(not requirement.required for requirement in definition.metric_requirements)
    assert {profile.profile_id for profile in definition.profiles} == {"standard"}
    for name in ("default", "evaluation", "training", "workflow"):
        document = load_module_config(_catalog(), f"module://reports-standard/report/{name}.yaml")
        assert document["provider"] == PROVIDER
        assert module.normalize_config(document["settings"], "settings") == document["settings"]
    script = f'''
import sys
sys.path[:0] = {[str(PROJECT / 'src'), str(ROOT / 'code/packages/ovlab-report-sdk/src')]!r}
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'numpy', 'matplotlib', 'jinja2', 'torch', 'ovlab_runner', 'ovlab_metrics', 'ovlab_metrics_standard'}}:
            raise AssertionError('runtime imported by control: ' + fullname)
sys.meta_path.insert(0, Block())
from ovlab_reports_standard.plugin import plugin
definition = plugin.describe()
assert sorted(asset.path for asset in definition.assets) == [
    'report_assets/profiles/evaluate-key-parameters.json',
    'report_assets/profiles/standard.yaml',
    'report_assets/profiles/train-key-parameters.json',
    'report_assets/static/dashboard.css',
    'report_assets/static/dashboard.js',
]
presentation = plugin.normalize_config({{}}, 'settings')['presentation']
assert presentation['id'] == 'standard' and 'template' not in presentation
'''
    checked = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize("settings", [
    {"figure_backend": "unsupported"},
    {"presentation": {"template": "benchmark/task-v1"}},
    {"unknown": True}, {"group_name": "../escape"}, {"presentation": {"template": "../arbitrary"}},
    {"presentation": {"charts": [{"id": "chart", "builder": "exec"}]}},
    {"training_key_parameters": {"file": "/etc/passwd"}},
])
def test_control_rejects_unsafe_or_unsupported_settings(settings):
    with pytest.raises(ReportModuleValidationError):
        _module().normalize_config(settings, "settings")


def test_missing_matplotlib_uses_svg_and_preserves_tables(tmp_path, monkeypatch):
    from xml.etree import ElementTree

    module = _module()
    from ovlab_reports_standard import exports
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setattr(exports, "_plot_backend", lambda: pytest.fail("unexpected Matplotlib import"))
    request = SimpleNamespace(config={}, output_kinds=("isolated",), runs=[SimpleNamespace(category="evaluate")])
    assert module.resolve_render_config(request) == {"figure_backend": "svg"}
    request.config = {"figure_backend": "matplotlib"}
    assert module.resolve_render_config(request) == request.config
    request.config = {}
    request.output_kinds = ("html",)
    assert module.resolve_render_config(request) == {}
    record = {
        "run_id": "example", "model": {"tasks": []}, "integrity_sha256": "a" * 64,
        "identity": {"experiment": {}, "model": {}, "checkpoint": {}},
        "configuration": {}, "created_at_utc": None, "suite": "fixture",
    }

    def recorded_rows(source, episode_id=None):
        return [{"run_id": source["run_id"], "task_id": "task", "episode_id": "ep", "episode_key": "ep",
                 "rollout_index": 0, "seed": 1, "success": True, "terminal_status": "success",
                 "instruction": "fixture", "metrics": [], "action_spec": None, "actions": [[1], [2]],
                 "requested_actions": [], "inference_ms": [2, 3], "rpc_ms": [], "closed_loop_ms": [],
                 "eef_positions": [], **exports._model_columns(source)}]

    monkeypatch.setattr(exports, "_episode_data", recorded_rows)
    target = tmp_path / "isolated"
    exports.render_isolated(record, target)
    assert len(list(target.rglob("*.svg"))) == 3
    assert (target / "episodes/tables/ep__timeseries.csv").read_text().splitlines()[1:] == ["0,1,2", "1,2,3"]
    grouped = tmp_path / "grouped"
    exports.render_grouped([record, dict(record, run_id="second")], grouped, group_name="comparison")
    assert len(list(grouped.rglob("*.svg"))) == 2
    for directory in (target, grouped):
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["figure_backend"] == "svg"
        assert "compact SVG" in metadata["omitted_figures"][0]
        page = (directory / "index.html").read_text()
        for path in directory.rglob("*.svg"):
            assert ElementTree.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"
            assert path.name in page


def test_relocated_statistical_bodies_keep_their_recorded_numerical_methods():
    # SHA-256 of ast.dump(include_attributes=False), generated with qualified
    # Python 3.10 from the approved Phase 2 baseline bfc8a35. Empty type_params
    # fields introduced in Python 3.12 are omitted for cross-version stability.
    # This fixed migration oracle needs neither deleted owners nor runtime Git.
    expected = {
        'derived.py:_success_summary': '4163402a4a544b153d45742e7dc074d457f0e6b2dba1c315aae2841ca97d351b',
        'statistics.py:_descriptive_statistics': '34ff0b0a81b904123684ef38a0d9759c1f6bc71732e96a566902d9412b2f2f7e',
        'derived.py:_chart_statistics': 'bf380cdd8de78fa54672d18be60cc0a6c870cd693c052f4a5f1971f9da2b34ee',
        'derived.py:_chart_svg': '90018f0895ac2674257155e36796b68f745cd4c1a713586db1f891fa8a5c862a',
        'exports.py:_wilson': 'e0364fdd2aa8f074d2cfe1e2ca39ab5581f4197a9140f68e32868ef7571f460b',
        'exports.py:_statistics_rows': '0a1c446a83d0b5824d87f32b9552f0a45960939cdb3d78a8f2465a1cf14c28c3',
        'exports.py:_action_metric_summary': '40259807a9f94b12cb1b7bde644330c02952da2d74f451204f44745aeff131b6',
        'exports.py:_run_summary': 'b9698e868f3bed7de4cb27f59bf19725119014d77ae48a3ea4cf0162c82a48bb',
        'comparison_index.py:build_evaluation_comparison': '2b794c538646000c16a39987bb3fea9f6f10f6e10489d6023c91e71e2f855936',
        'comparison_index.py:build_training_comparison': '8eec6bd97d6e56817dff3cf16815606e1f553f8e2433c9efaa737598e3a33077',
        'comparison_index.py:_change': '67f8cb5dc819b7f1d665350dcbe6e59b66969123f591ebf0340a26efcefa4d12',
    }
    new = PROJECT / "src/ovlab_reports_standard"
    for identity, checksum in expected.items():
        filename, function_name = identity.split(":")
        functions = {node.name: node for node in ast.parse((new / filename).read_text()).body
                     if isinstance(node, ast.FunctionDef)}
        function = functions[function_name]
        for node in ast.walk(function):
            if hasattr(node, "type_params") and not node.type_params:
                del node.type_params
        actual = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
        assert actual == checksum, identity


def test_evaluation_html_preserves_recorded_results_counts_and_canonical_bytes(tmp_path):
    source = _evaluation(tmp_path / "runs")
    before = file_inventory(source)
    stage = tmp_path / "exports" / "html"
    _render(_module(), stage, (open_evaluation_run(source),))
    model = json.loads((stage / "model.json").read_text())
    dashboard = json.loads((stage / "report.json").read_text())
    assert dashboard["counts"]["episodes"] == 2
    assert dashboard["counts"]["executed_actions"] == 6
    custom = next(row for row in model["recorded_metric_results"] if row["metric_id"] == "external.custom_run")
    assert custom["value"] == 0 and custom["scope"] == "run"
    assert next(row for row in dashboard["metric_compatibility"] if row["metric_id"] == "external.custom_run")["status"] == "recorded"
    assert any(row["status"] == "unavailable" for row in dashboard["metric_compatibility"])
    assert 'window.ovlabReceiveReportModel' in (stage / "data/model.js").read_text()
    assert '<script>alert(' not in (stage / "index.html").read_text()
    assert file_inventory(source) == before


def test_isolated_export_keeps_all_scopes_and_unavailable_reasons(tmp_path):
    source = _evaluation(tmp_path / "runs", rollouts=1)
    before = file_inventory(source)
    stage = tmp_path / "exports" / "isolated"
    _render(_module(), stage, (open_evaluation_run(source),), kind="isolated")
    with (stage / "recorded-metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    assert next(row for row in metrics if row["metric_id"] == "external.custom_run")["value"] == "0"
    action = next((stage / "episodes/tables").glob("*__action-metrics.csv"))
    with action.open(newline="") as stream:
        unavailable = [row for row in csv.DictReader(stream) if row["status"] == "unavailable"]
    assert unavailable and all(row["reason"] for row in unavailable)
    assert "recorded-metrics.csv" in (stage / "index.html").read_text()
    assert file_inventory(source) == before


def test_training_html_isolated_and_grouped_use_only_recorded_telemetry(tmp_path):
    first = _training(tmp_path / "runs", "train-a")
    second = _training(tmp_path / "runs", "train-b")
    third = _training(tmp_path / "runs", "train-c", dataset="other-data")
    before = file_inventory(first)
    module = _module()
    _render(module, tmp_path / "html", (open_training_run(first),))
    model = json.loads((tmp_path / "html/model.json").read_text())
    assert model["system_metrics"]["estimated_total_gflops"] == 15.0
    assert next(row for row in model["charts"]["vram_tracking"]["rows"] if row["series"] == "allocated")["maximum"] == 2.0
    _render(module, tmp_path / "isolated", (open_training_run(first),), kind="isolated")
    assert (tmp_path / "isolated/metrics.jsonl").read_bytes() == (first / "metrics.jsonl").read_bytes()
    _render(module, tmp_path / "grouped", (open_training_run(first), open_training_run(second)), kind="grouped")
    assert json.loads((tmp_path / "grouped/comparison.json").read_text())["status"] == "comparable"
    _render(module, tmp_path / "incompatible", (open_training_run(first), open_training_run(third)), kind="grouped")
    assert json.loads((tmp_path / "incompatible/comparison.json").read_text())["status"] == "not_comparable"
    assert file_inventory(first) == before


def test_selectors_must_be_applied_and_categories_cannot_be_mixed(tmp_path):
    view = open_training_run(_training(tmp_path / "runs"))
    for index, (kind, config) in enumerate((("html", {"episode_id": "episode-one"}),
                                            ("isolated", {"task_id": "task-one"}))):
        stage = tmp_path / str(index)
        stage.mkdir()
        with pytest.raises(ReportModuleCompatibilityError, match="selection"):
            _module().render(ReportRequest((view,), stage, "standard", config, (kind,)))


def test_multi_output_inventory_keeps_manifest_links_at_the_artifact_root(tmp_path):
    view = open_training_run(_training(tmp_path / "runs"))
    stage = tmp_path / "combined"
    stage.mkdir()
    output = _module().render(ReportRequest((view,), stage, "standard", {}, ("html", "isolated")))
    assert (stage / "html/model.json").is_file() and (stage / "isolated/metrics.csv").is_file()
    assert 'href="../manifest.json"' in (stage / "html/index.html").read_text()
    assert len(output.files) == len(list(path for path in stage.rglob("*") if path.is_file()))


def test_workflow_render_body_supports_initial_empty_snapshot_and_rejects_cycles(tmp_path):
    from ovlab_reports_standard.workflow_overview import render_workflow_overview
    plan = {"id": "workflow", "name": '<script>alert("workflow")</script>', "nodes": [
        {"id": "workflow", "path": "", "children": ["child"], "execute": []},
        {"id": "child", "path": "child", "children": [], "execute": ["train"]}], "steps": []}
    result = {"experiment_id": "workflow-one", "status": "running", "nodes": {}, "grouped": {}}
    context = {"workflow": {"plan": plan, "result": result, "locations": []}}
    output = _module().render(ReportRequest((), tmp_path, "standard", {}, ("overview",), context))
    assert {file.path for file in output.files} == {"index.html", "experiment.json", "workflow-plan.json"}
    assert (tmp_path / "experiment.json").is_file()
    assert 'Waiting to run' in (tmp_path / "index.html").read_text()
    assert '<script>alert("workflow")</script>' not in (tmp_path / "index.html").read_text()
    plan["nodes"][0]["children"] = [""]
    with pytest.raises(ReportModuleValidationError, match="unknown child"):
        render_workflow_overview(tmp_path, context)


def test_frozen_provider_renders_with_original_source_and_scientific_providers_absent(tmp_path):
    source = _evaluation(tmp_path / "runs", rollouts=1)
    training = _training(tmp_path / "runs", "frozen-training")
    before = (file_inventory(source), file_inventory(training))
    project = tmp_path / "source-project"
    shutil.copytree(PROJECT, project, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    artifact = freeze_module_artifact(_catalog(project), (PROVIDER,), tmp_path / "artifacts", purpose="report")
    shutil.rmtree(project)
    stage = tmp_path / "frozen-render"
    stage.mkdir()
    training_stage = tmp_path / "frozen-training-render"
    training_stage.mkdir()
    paths = [str(path) for group in ("code/packages", "code/apps") for path in sorted((ROOT / group).glob("*/src"))]
    script = f'''
import sys
sys.path[:0] = {paths!r}
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'ovlab_metrics_standard', 'ovlab_libero', 'ovlab_openvla', 'ovlab_openvla_training', 'ovlab_openvla_oft', 'ovlab_openvla_quic', 'torch', 'jinja2', 'markupsafe'}}:
            raise AssertionError('unexpected renderer dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from pathlib import Path
from ovlab_benchctl.module_artifacts import artifact_catalog
from ovlab_benchctl.module_catalog import load_module
from ovlab_runner.canonical_readers import open_evaluation_run, open_training_run
from ovlab_report_sdk.runtime import ReportRequest
import socket
def no_network(*args, **kwargs):
    raise AssertionError('report renderer attempted network access')
socket.create_connection = no_network
socket.socket = no_network
module = load_module(artifact_catalog({str(artifact.path)!r}), {PROVIDER!r}, expected_kind='report')
output = module.render(ReportRequest((open_evaluation_run({str(source)!r}),), Path({str(stage)!r}), 'standard'))
assert output.validate_files(Path({str(stage)!r}))
training_output = module.render(ReportRequest((open_training_run({str(training)!r}),), Path({str(training_stage)!r}), 'standard', output_kinds=('html', 'isolated')))
assert training_output.validate_files(Path({str(training_stage)!r}))
assert not any(name.startswith('ovlab_metrics_standard') for name in sys.modules)
'''
    checked = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    assert (stage / "assets/dashboard.js").is_file()
    assert (training_stage / "html/assets/dashboard.js").is_file()
    assert (training_stage / "isolated/metrics.csv").is_file()
    assert (file_inventory(source), file_inventory(training)) == before


def test_grouped_evaluation_preserves_method_and_suite_eligibility(tmp_path, monkeypatch):
    first = _evaluation(tmp_path / "runs", "group-a", rollouts=1)
    second = _evaluation(tmp_path / "runs", "group-b", rollouts=1)
    metric_file = next(second.glob("tasks/*/metrics.task.json"))
    values = json.loads(metric_file.read_text())
    for metric in values:
        if metric["metric_id"] == "action.variance":
            metric["metric_version"] = "2.0.0"
    _write_json(metric_file, values)
    from ovlab_runner.reporting import integrity_document
    _write_json(second / "integrity.json", integrity_document(second))
    from ovlab_reports_standard import exports
    # Eligibility is evaluated before comparative figures; their numerical
    # helpers have separate fixed-method equivalence coverage above.
    monkeypatch.setattr(exports, "_group_figures", lambda *args: [])
    stage = tmp_path / "grouped"
    _render(_module(), stage, (open_evaluation_run(first), open_evaluation_run(second)), kind="grouped")
    metadata = json.loads((stage / "metadata.json").read_text())
    assert metadata["comparison"]["status"] == "incompatible_metrics"
    assert "action.variance" in metadata["comparison"]["incompatible_metric_ids"]
    assert any(row.get("metric_version") == "2.0.0" and row["status"] == "incompatible"
               for rows in metadata["metric_compatibility"].values() for row in rows)
    records = [exports._source_record(first), exports._source_record(second)]
    records[0]["suite"], records[1]["suite"] = "suite-a", "suite-b"
    strict = tmp_path / "strict"
    strict.mkdir()
    with pytest.raises(Exception, match="incompatible benchmark suites"):
        exports.render_grouped(records, strict, group_name="suite-check", experiment_scope=False)


def test_episode_selection_limits_generic_export_results(tmp_path):
    source = _evaluation(tmp_path / "runs", rollouts=2)
    view = open_evaluation_run(source)
    episode_id = next(metric["episode_id"] for metric in view.metric_results if metric["scope"] == "episode")
    stage = tmp_path / "episode"
    _render(_module(), stage, (view,), kind="isolated", config={"episode_id": episode_id})
    with (stage / "recorded-metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {row["episode_id"] for row in rows} == {episode_id}
    assert {row["scope"] for row in rows} == {"episode"}


def test_standard_module_publishes_through_generic_core_and_verifies_without_renderer(tmp_path):
    from ovlab_runner.report_publication import ReportPublisher
    source = _training(tmp_path / "runs")
    publisher = ReportPublisher(tmp_path / "exports")
    request = {"runs": (open_training_run(source),), "profile_id": "standard",
               "config": {}, "output_kinds": ("html", "isolated")}
    selection = {"provider": PROVIDER, "source_sha256": "a" * 64, "image_id": "sha256:" + "b" * 64}
    first = publisher.publish(_module(), request, selection=selection, target_namespace="train/fixture/standard")
    second = publisher.publish(_module(), request, selection=selection, target_namespace="train/fixture/standard")
    assert first["reused"] is False and second["reused"] is True
    target = Path(first["output"])
    assert (target / "manifest.json").is_file()
    assert 'href="../manifest.json"' in (target / "html/index.html").read_text()
    paths = [str(ROOT / "code/apps/runner/src")]
    script = f'''
import sys
sys.path[:0] = {paths!r}
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'ovlab_reports_standard', 'ovlab_metrics_standard', 'numpy', 'matplotlib', 'jinja2', 'torch'}}:
            raise AssertionError('renderer imported during historical verification: ' + fullname)
sys.meta_path.insert(0, Block())
from ovlab_runner.report_verification import verify_report_bundle
assert verify_report_bundle({str(target)!r})['integrity'] == 'verified'
'''
    checked = subprocess.run([sys.executable, "-I", "-S", "-c", script], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr


def test_report_imports_use_only_public_evidence_and_remain_acyclic():
    from graphlib import TopologicalSorter

    directory = PROJECT / "src/ovlab_reports_standard"
    graph = TopologicalSorter()
    for path in directory.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    dependencies = [node.module] if node.module else [item.name for item in node.names]
                    graph.add(path.stem, *dependencies)
                    continue
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            else:
                continue
            for name in names:
                if name.startswith("ovlab_reports_standard."):
                    graph.add(path.stem, name.split(".")[1])
                if name.split(".")[0] == "ovlab_runner":
                    assert name == "ovlab_runner.evidence", path.name
    tuple(graph.static_order())
