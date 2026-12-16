"""Publication and historical byte verification need no concrete renderer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from ovlab_report_sdk.plugin import (
    AssetDefinition, ReportDefinition, ReportMetricRequirement,
    ReportModuleCompatibilityError, ReportProfile,
)
from ovlab_report_sdk.runtime import ReportFile, ReportOutput, ReportRequest
from ovlab_runner.canonical_readers import (
    canonical_bytes, digest, file_inventory, open_evaluation_run, open_training_run,
    read_json, read_metrics, sha256, verify_training_run,
)
from ovlab_runner.errors import ArtifactError, ReportingRendererError
from ovlab_runner.report_publication import ReportPublisher
from ovlab_runner.report_verification import verify_historical_report, verify_report, verify_report_bundle


def _json(path, value):
    path.write_bytes(canonical_bytes(value))


def _training(root):
    root.mkdir(parents=True)
    _json(root / "training-plan.json", {"scientific": {}})
    _json(root / "result.json", {"status": "completed"})
    (root / "metrics.jsonl").write_text('{"global_step":1,"training_loss":0.5}\n')
    _json(root / "manifest.json", {
        "schema_version": "ovlab.training-run/v1", "run_id": root.name, "status": "completed",
        "files": [{"path": row["path"], "size": row["size_bytes"], "sha256": row["sha256"]}
                  for row in file_inventory(root)],
    })
    return open_training_run(root)


def _evaluation(root):
    root.mkdir(parents=True)
    _json(root / "manifest.started.json", {"run_id": root.name})
    _json(root / "manifest.completed.json", {"status": "completed"})
    _json(root / "metrics.run.json", [{"metric_id": "fixture.result", "metric_version": "1",
                                      "scope": "run", "unit": "count", "value": 2, "status": "available"}])
    _json(root / "integrity.json", {"schema_version": "ovlab-integrity/1.0.0", "algorithm": "sha256",
                                   "files": list(file_inventory(root))})
    return open_evaluation_run(root)


class Module:
    def __init__(self, behavior="ok", *, asset="a", requirements=()):
        self.behavior = behavior
        self.asset = asset
        self.requirements = requirements
        self.calls = 0
        self.staging = None

    def describe(self):
        return ReportDefinition("fixture", "Fixture", "Fixture report",
                                ("ovlab.training-run/v1", "ovlab-run/1.0.0"),
                                ("train", "evaluate"), (ReportProfile("standard", "Standard"),),
                                metric_requirements=self.requirements,
                                assets=(AssetDefinition("style.css", digest(self.asset)),),
                                output_kinds=("html", "isolated", "overview"))

    def normalize_config(self, document, path):
        return {"label": str(document.get("label", "fixture"))}

    def render(self, request):
        self.calls += 1
        self.staging = request.staging
        if self.behavior == "fail":
            (request.staging / "partial.html").write_text("partial")
            raise RuntimeError("fixture render error")
        (request.staging / "index.html").write_text(request.config["label"])
        if self.behavior == "extra":
            (request.staging / "extra.txt").write_text("unlisted")
        elif self.behavior == "symlink":
            (request.staging / "linked").symlink_to(request.runs[0].root / "result.json")
        elif self.behavior == "mutate":
            (request.runs[0].root / "result.json").write_text("{}")
        elif self.behavior == "hardlink":
            (request.staging / "index.html").unlink()
            os.link(request.runs[0].root / "result.json", request.staging / "index.html")
        elif self.behavior == "stage_symlink":
            (request.staging / "index.html").unlink()
            request.staging.rmdir()
            request.staging.symlink_to(request.runs[0].root, target_is_directory=True)
            return ReportOutput((ReportFile("result.json"),))
        elif self.behavior == "reserved":
            (request.staging / "manifest.json").write_text("{}")
            return ReportOutput((ReportFile("index.html"), ReportFile("manifest.json")))
        return ReportOutput((ReportFile("index.html", "text/html"),))


def _request(run, **kwargs):
    return {"runs": (run,), "profile_id": "standard", **kwargs}


def _selection(**kwargs):
    return {"provider": "module:report:fixture/main", "source_sha256": "1" * 64,
            "dependency_lock_sha256": "2" * 64, "image": "sha256:" + "3" * 64, **kwargs}


def test_optional_runtime_configuration_participates_in_cache_identity(tmp_path):
    class Adaptive(Module):
        def resolve_render_config(self, request):
            return {**request.config, "label": self.backend}

    module = Adaptive()
    request = _request(_evaluation(tmp_path / "runs/example"))
    publisher = ReportPublisher(tmp_path / "exports")
    outputs = []
    for module.backend in ("compact", "extended", "compact"):
        result = publisher.publish(module, request, selection=_selection())
        outputs.append(result["build_id"])
        target = Path(result["output"])
        assert read_json(target / "manifest.json")["identity_inputs"]["config"]["label"] == module.backend
        assert (target / "index.html").read_text() == module.backend
        assert verify_report_bundle(target)["integrity"] == "verified"
    assert outputs[0] == outputs[2] != outputs[1]
    assert module.calls == 2


def test_publisher_immutable_cache_identity_and_portable_locations(tmp_path):
    run = _training(tmp_path / "runs/train/fixture")
    before = file_inventory(run.root)
    publisher = ReportPublisher(tmp_path / "reports")
    module = Module()
    first = publisher.publish(module, _request(run), selection=_selection(project_root="/old/project"))
    second = publisher.publish(module, _request(run), selection=_selection(project_root="/moved/project"))
    assert first["build_id"] == second["build_id"]
    assert first["reused"] is False and second["reused"] is True and module.calls == 1
    target = Path(first["output"])
    assert module.staging.parent == target.parent
    assert not module.staging.exists()
    manifest = read_json(target / "manifest.json")
    assert not Path(manifest["identity_inputs"]["canonical_sources"][0]["source_root"]).is_absolute()
    assert file_inventory(run.root) == before
    assert verify_report(target)["integrity"] == "verified"
    assert verify_report_bundle(target, source_roots={run.run_id: run.root})["integrity"] == "verified"


def test_provider_controls_preserve_path_like_text_for_exact_replay(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    selected = _selection(settings={"title": "/experiment", "path": "/display/only"},
                          definition={"description": "/recorded description"})
    publisher = ReportPublisher(tmp_path / "reports")
    first = publisher.publish(Module(), _request(run), selection=selected)
    recorded = read_json(Path(first["output"]) / "manifest.json")["identity_inputs"]["selection"]
    assert recorded == selected
    second = publisher.publish(Module(), _request(run), selection=recorded)
    assert second["build_id"] == first["build_id"] and second["reused"]


@pytest.mark.parametrize("change", ["asset", "config", "source", "dependency", "image", "output"])
def test_every_renderer_identity_input_invalidates_cache(tmp_path, change):
    run = _training(tmp_path / "runs/fixture")
    publisher = ReportPublisher(tmp_path / "reports")
    first = publisher.publish(Module(), _request(run), selection=_selection())
    module, request, selected = Module(), _request(run), _selection()
    if change == "asset":
        module.asset = "b"
    elif change == "config":
        request["config"] = {"label": "other"}
    elif change == "source":
        selected["source_sha256"] = "4" * 64
    elif change == "dependency":
        selected["dependency_lock_sha256"] = "4" * 64
    elif change == "image":
        selected["image"] = "sha256:" + "4" * 64
    else:
        request["output_kinds"] = ("isolated",)
    second = publisher.publish(module, request, selection=selected)
    assert first["build_id"] != second["build_id"]


@pytest.mark.parametrize("behavior,match", [("extra", "unlisted"), ("symlink", "symlink"),
                                            ("reserved", "publication manifests"), ("mutate", "checksum"),
                                            ("hardlink", "hard link"), ("stage_symlink", "staging directory")])
def test_output_inventory_and_canonical_write_guards(tmp_path, behavior, match):
    run = _training(tmp_path / "runs/fixture")
    with pytest.raises(ArtifactError, match=match):
        ReportPublisher(tmp_path / "reports").publish(Module(behavior), _request(run), selection=_selection())
    assert not list((tmp_path / "reports/reports").glob("*.partial"))
    assert not (tmp_path / "reports/reports/latest.json").exists()
    if behavior in {"hardlink", "stage_symlink"}:
        assert verify_training_run(run.root)["status"] == "completed"


def test_failed_render_preserves_prior_valid_build_and_latest(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    publisher = ReportPublisher(tmp_path / "reports")
    good = publisher.publish(Module(), _request(run), selection=_selection())
    latest = tmp_path / "reports/reports/latest.json"
    before = latest.read_bytes()
    with pytest.raises(ReportingRendererError, match="fixture render error"):
        publisher.publish(Module("fail"), _request(run, config={"label": "new"}), selection=_selection())
    assert latest.read_bytes() == before
    assert verify_report(good["output"])["integrity"] == "verified"
    assert not list(latest.parent.glob(".*.partial"))


def test_concurrent_publishers_render_once_and_share_verified_cache(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    module = Module()
    def publish(_):
        return ReportPublisher(tmp_path / "reports").publish(module, _request(run), selection=_selection())
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(publish, range(8)))
    assert module.calls == 1
    assert sum(not result["reused"] for result in results) == 1
    assert len({result["build_id"] for result in results}) == 1


def test_latest_failure_rolls_back_new_build_and_preserves_prior(tmp_path, monkeypatch):
    import ovlab_runner.report_publication as publication
    run = _training(tmp_path / "runs/fixture")
    publisher = ReportPublisher(tmp_path / "reports")
    good = publisher.publish(Module(), _request(run), selection=_selection())
    namespace = Path(good["output"]).parent
    prior = (namespace / "latest.json").read_bytes()
    def fail(*args):
        raise OSError("fixture pointer failure")
    monkeypatch.setattr(publication, "_atomic_json", fail)
    with pytest.raises(OSError, match="pointer failure"):
        publisher.publish(Module(), _request(run, config={"label": "new"}), selection=_selection())
    assert (namespace / "latest.json").read_bytes() == prior
    assert [path for path in namespace.iterdir() if path.is_dir()] == [Path(good["output"])]
    assert verify_report(good["output"])["integrity"] == "verified"


def test_joint_data_root_relocation_keeps_links_and_build_identity(tmp_path):
    run = _training(tmp_path / "original/runs/fixture")
    first = ReportPublisher(tmp_path / "original/reports").publish(Module(), _request(run), selection=_selection())
    shutil.copytree(tmp_path / "original", tmp_path / "relocated")
    moved = open_training_run(tmp_path / "relocated/runs/fixture")
    second = ReportPublisher(tmp_path / "relocated/reports").publish(Module(), _request(moved), selection=_selection())
    assert first["build_id"] == second["build_id"] and second["reused"]
    independent = _training(tmp_path / "elsewhere/fixture")
    third = ReportPublisher(tmp_path / "relocated/reports").publish(Module(), _request(independent), selection=_selection())
    assert third["build_id"] != second["build_id"]


def test_output_limits_and_source_root_bounds(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    with pytest.raises(ArtifactError, match="byte limits"):
        ReportPublisher(tmp_path / "reports", max_total_bytes=2).publish(Module(), _request(run), selection=_selection())
    with pytest.raises(ArtifactError, match="aggregate"):
        ReportPublisher(tmp_path / "reports", max_source_files=4).publish(
            Module(), {"runs": (run, _training(tmp_path / "runs/another")), "profile_id": "standard"}, selection=_selection())
    with pytest.raises(ArtifactError, match="separate"):
        ReportPublisher(run.root).publish(Module(), _request(run), selection=_selection())
    good = ReportPublisher(tmp_path / "reports").publish(Module(), _request(run), selection=_selection())
    other = _training(tmp_path / "runs/other")
    with pytest.raises(ArtifactError, match="source_roots"):
        verify_report_bundle(good["output"], source_roots={run.run_id: other.root})


def test_namespace_symlink_is_rejected_before_creating_any_canonical_directory(tmp_path):
    run = _training(tmp_path / "data/runs/fixture")
    (tmp_path / "data/alias").symlink_to(run.root, target_is_directory=True)
    before = file_inventory(run.root)
    with pytest.raises(ArtifactError, match="symlink"):
        ReportPublisher(tmp_path / "data").publish(
            Module(), _request(run), selection=_selection(), target_namespace="alias/attempt")
    assert not (run.root / "attempt").exists()
    assert file_inventory(run.root) == before


@pytest.mark.parametrize("field", ["manifest", "metric_results", "schema_version"])
def test_canonical_view_must_match_recorded_bytes(tmp_path, field):
    run = _training(tmp_path / "runs/fixture")
    changed = {"manifest": {**run.manifest, "unrecorded": True},
               "metric_results": ({"global_step": 1, "training_loss": 999},),
               "schema_version": "ovlab-run/1.0.0"}[field]
    forged = replace(run, **{field: changed})
    with pytest.raises(ArtifactError, match="canonical view differs"):
        ReportPublisher(tmp_path / "reports").publish(Module(), _request(forged), selection=_selection())


def test_generic_metric_schema_profile_and_output_compatibility(tmp_path):
    run = _evaluation(tmp_path / "runs/fixture")
    publisher = ReportPublisher(tmp_path / "reports")
    requirement = ReportMetricRequirement("fixture.result", ("1",), "count", ("run",))
    assert publisher.publish(Module(requirements=(requirement,)), _request(run), selection=_selection())["integrity"] == "verified"
    incompatible = ReportMetricRequirement("fixture.result", ("2",), "count", ("run",))
    with pytest.raises(ReportModuleCompatibilityError, match="missing or incompatible"):
        publisher.publish(Module(requirements=(incompatible,)), _request(run), selection=_selection())
    with pytest.raises(ReportModuleCompatibilityError, match="profile"):
        publisher.publish(Module(), _request(run, profile_id="unknown"), selection=_selection())
    with pytest.raises(ReportModuleCompatibilityError, match="output kinds"):
        publisher.publish(Module(), _request(run, output_kinds=("unknown",)), selection=_selection())


def test_canonical_tampering_and_unlisted_output_are_detected(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    good = ReportPublisher(tmp_path / "reports").publish(Module(), _request(run), selection=_selection())
    target = Path(good["output"])
    (target / "unlisted.txt").write_text("extra")
    with pytest.raises(ArtifactError, match="unexpected"):
        verify_report(target)
    (target / "unlisted.txt").unlink()
    (run.root / "metrics.jsonl").write_text("{}\n")
    with pytest.raises(ArtifactError, match="checksum"):
        verify_report(target)


def test_readers_reject_unsafe_paths_duplicate_keys_and_symlinks(tmp_path):
    run = _training(tmp_path / "runs/fixture")
    manifest = read_json(run.root / "manifest.json")
    manifest["files"][0]["path"] = "../outside"
    _json(run.root / "manifest.json", manifest)
    with pytest.raises(ArtifactError, match="relative"):
        verify_training_run(run.root)
    document = tmp_path / "duplicate.json"
    document.write_text('{"x":1,"x":2}')
    with pytest.raises(ArtifactError, match="duplicate"):
        read_json(document)
    document.write_text('{"x":NaN}\n')
    with pytest.raises(ArtifactError, match="non-finite"):
        read_metrics(document)
    (tmp_path / "link").symlink_to(run.root, target_is_directory=True)
    with pytest.raises(ArtifactError, match="symlink"):
        file_inventory(tmp_path)


def _historical(tmp_path, schema):
    train = _training(tmp_path / "runs/train")
    evaluation = _evaluation(tmp_path / "runs/eval")
    inputs = {"training_manifest_sha256": sha256(train.root / "manifest.json"),
              "metrics_sha256": sha256(train.root / "metrics.jsonl"),
              "result_sha256": sha256(train.root / "result.json"),
              "plan_sha256": sha256(train.root / "training-plan.json"), "data_flow_sha256": None}
    identity = {"canonical_inputs": [{"path": "integrity.json", "size_bytes": (evaluation.root / "integrity.json").stat().st_size,
                                     "sha256": sha256(evaluation.root / "integrity.json")}], "renderer": "removed@1"}
    manifest = {"schema_version": schema}
    filename = "manifest.json"
    if schema == "ovlab.training-performance-report-manifest/v1":
        identity = {"source": inputs, "renderer": "removed@1"}
        manifest["training_run_id"] = train.run_id
    elif schema == "ovlab.interactive-report/v1":
        identity = {"source_identity": identity, "renderer": "removed@1"}
        manifest["run_id"] = evaluation.run_id
    elif schema == "ovlab.report-manifest/v1":
        manifest["run_id"] = evaluation.run_id
    elif schema == "ovlab.training-export/v1":
        filename = "metadata.json"
        manifest.update(export_type="isolated", name=train.run_id,
                        source_integrity={train.run_id: sha256(train.root / "manifest.json")})
    else:
        filename = "metadata.json"
        manifest.update(export_type="isolated", source={"run": evaluation.run_id,
                        "canonical_integrity_sha256": sha256(evaluation.root / "integrity.json")})
    target = tmp_path / "artifact" / (digest(identity)[:20] if filename == "manifest.json" else "export")
    target.mkdir(parents=True)
    (target / "index.html").write_text("historical")
    manifest["files"] = list(file_inventory(target))
    if filename == "manifest.json":
        manifest.update(identity_inputs=identity, derived_build_id=target.name)
        manifest["manifest_payload_sha256"] = digest(manifest)
    _json(target / filename, manifest)
    return target, {train.run_id: train.root, evaluation.run_id: evaluation.root}


@pytest.mark.parametrize("schema", ["ovlab.report-manifest/v1", "ovlab.training-performance-report-manifest/v1",
                                     "ovlab.interactive-report/v1", "ovlab.export-metadata/v2", "ovlab.training-export/v1"])
def test_historical_verification_uses_recorded_bytes_without_current_renderer(tmp_path, schema):
    target, sources = _historical(tmp_path, schema)
    assert verify_historical_report(target, source_roots=sources)["integrity"] == "verified"
    (target / "index.html").write_text("changed")
    with pytest.raises(ArtifactError, match="checksum"):
        verify_historical_report(target, source_roots=sources)


@pytest.mark.parametrize("schema", ["ovlab.report-manifest/v1", "ovlab.training-performance-report-manifest/v1",
                                     "ovlab.interactive-report/v1", "ovlab.export-metadata/v2", "ovlab.training-export/v1"])
def test_historical_bytes_verify_after_original_data_root_is_removed(tmp_path, schema):
    original = tmp_path / "original"
    target, sources = _historical(original, schema)
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    moved_target = relocated / target.relative_to(original)
    moved_sources = {key: relocated / root.relative_to(original) for key, root in sources.items()}
    shutil.rmtree(original)
    assert verify_historical_report(moved_target, source_roots=moved_sources)["integrity"] == "verified"


@pytest.mark.skipif("context" not in ReportRequest.__dataclass_fields__, reason="context SDK activates after phase 2 commit")
def test_context_snapshot_identity_and_context_only_workflow(tmp_path):
    context = {"workflow": {"plan": {"id": "workflow"}, "result": {"status": "running"}, "locations": []}}
    publisher = ReportPublisher(tmp_path / "reports")
    request = {"runs": (), "profile_id": "standard", "output_kinds": ("overview",)}
    first = publisher.publish(Module(), request, selection=_selection(), context=context)
    context["workflow"]["result"]["status"] = "completed"
    second = publisher.publish(Module(), request, selection=_selection(), context=context)
    assert first["build_id"] != second["build_id"]
    assert read_json(Path(first["output"]) / "manifest.json")["context"]["workflow"]["result"]["status"] == "running"
    assert verify_report(first["output"])["integrity"] == "verified"


def test_neutral_readers_and_verifiers_do_not_import_renderers_or_science(tmp_path):
    historical, sources = _historical(tmp_path / "history", "ovlab.interactive-report/v1")
    run = _training(tmp_path / "new/runs/fixture")
    generic = ReportPublisher(tmp_path / "new/reports").publish(Module(), _request(run), selection=_selection())
    script = """
import importlib.abc, json, sys
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy','torch','matplotlib','jinja2','ovlab_metrics_standard','ovlab_reports_standard','ovlab_benchmarks','ovlab_policies'}:
            raise RuntimeError('unexpected dependency: '+fullname)
        if fullname in {'ovlab_runner.derived','ovlab_runner.interactive','ovlab_runner.training_derived','ovlab_runner.exports'}:
            raise RuntimeError('unexpected renderer: '+fullname)
sys.meta_path.insert(0, Reject())
import ovlab_runner.canonical_readers, ovlab_runner.report_verification, ovlab_runner.report_publication
from ovlab_runner.report_verification import verify_report
assert verify_report(sys.argv[1], source_roots=json.loads(sys.argv[2]))['integrity']=='verified'
assert verify_report(sys.argv[3])['integrity']=='verified'
"""
    subprocess.run([sys.executable, "-c", script, str(historical),
                    json.dumps({key: str(root) for key, root in sources.items()}), generic["output"]], check=True)


def test_new_publication_parents_are_group_writable_with_a_restrictive_umask(tmp_path):
    run = _training(tmp_path / "runs/train/fixture")
    previous = os.umask(0o077)
    try:
        result = ReportPublisher(tmp_path / "reports").publish(
            Module(), _request(run), selection=_selection(), target_namespace="html/fixture")
    finally:
        os.umask(previous)
    target = Path(result["output"])
    for parent in (tmp_path / "reports", target.parent.parent, target.parent):
        assert parent.stat().st_mode & 0o7777 == 0o2770
