"""Selected metric builds and exact offline replay survive host source removal."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.module_artifacts import verify_module_artifact
from ovlab_benchctl.module_execution import (
    metric_execution_plan, module_store_root, prepare_metric_execution,
    recorded_recompute_image, validate_metric_execution, verify_metric_selection_bundle,
)

ROOT = Path(__file__).resolve().parents[4]
REF = "module:metric:example-metric/trace-length"


class Docker:
    """Only inspection is permitted; the independently tested builder is stubbed."""
    def __init__(self):
        self.images, self.calls, self.builds = {}, [], []
        self.add("benchmark:local", "a" * 64)
        self.add("reporting:local", "b" * 64)

    def add(self, tag, digest, labels=None):
        row = {"Id": "sha256:" + digest, "Config": {"Labels": labels or {}, "User": "10001:10001"}}
        self.images[tag] = self.images[row["Id"]] = row
        return row

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        assert command[:3] == ["docker", "image", "inspect"], command
        row = self.images.get(command[-1])
        return SimpleNamespace(returncode=0 if row else 1, stdout=json.dumps(row) if row else "")

    def builder(self, artifact_path, *, base_image, image, dry_run=False, **kwargs):
        artifact = verify_module_artifact(artifact_path)
        base = self.images[base_image]["Id"]
        signature = hashlib.sha256((artifact.artifact_id + base).encode()).hexdigest()
        result = {"base_image_id": base, "build_sha256": signature}
        if not dry_run:
            self.builds.append((artifact.purpose, image))
            self.add(image, hashlib.sha256((signature + "image").encode()).hexdigest(), {
                "io.github.ovlab.module-artifact.sha256": artifact.sha256,
                "io.github.ovlab.module-build.sha256": signature,
                "io.github.ovlab.module-purpose": artifact.purpose,
                "io.github.ovlab.module-base.image": base,
                "io.github.ovlab.deployment.contract": "canonical-readonly-reporting-v2",
            })
        return result


@pytest.fixture
def setup(tmp_path, monkeypatch):
    project = tmp_path / "project"
    shutil.copytree(ROOT / "examples/module-extensions/metric-example", project)
    catalog = ExtensionCatalog(tmp_path / "ovlab", document={"schema_version": "ovlab.extensions/v1", "projects": {
        "example-metric": {"source": {"kind": "local", "path": str(project)}},
        "unused": {"source": {"kind": "git", "url": "https://unused.invalid/repo", "commit": "a" * 40}},
    }})
    documents = {REF: {"schema_version": "0.1.0", "kind": "metric", "provider": REF, "settings": {}}}
    selection = SimpleNamespace(providers={"example.trace_length": REF}, module_hash="c" * 64,
        selected_lock=catalog.snapshot(provider_refs=[REF]).lock, normalized_config_documents=lambda: documents)
    docker = Docker()
    monkeypatch.setattr("ovlab_benchctl.module_build.build_module_image", docker.builder)
    return catalog, selection, docker, tmp_path / "data/modules", project


def prepare(setup):
    catalog, selection, docker, store, _ = setup
    return prepare_metric_execution(catalog.root, selection, benchmark_image="benchmark:local", reporting_image="reporting:local",
                                    store_root=store, offline=True, runner=docker, catalog=catalog)


def canonical(tmp_path, execution):
    runs = tmp_path / "canonical/runs"
    run = runs / "experiment/evaluate/smoke_2026-11-26_12-00-00_12345678"
    run.mkdir(parents=True)
    (run / "manifest.completed.json").write_text("{}")
    plan = {"metadata": {"metric_execution": execution, "metric_module_hash": execution["module_hash"]}}
    (run / "plan.json").write_text(json.dumps(plan))
    seal(run)
    return runs, run


def seal(run):
    payload = (run / "plan.json").read_bytes()
    (run / "integrity.json").write_text(json.dumps({"algorithm": "sha256", "files": [
        {"path": "plan.json", "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)},
    ]}))


def test_prepare_builds_only_evaluation_and_neutral_recompute_and_persists_sources(setup):
    _, _, docker, store, project = setup
    execution = prepare(setup)
    assert validate_metric_execution(execution) == execution
    assert {purpose for purpose, _ in docker.builds} == {"evaluation", "recompute"}
    assert execution["evaluation"]["base_image_id"] == "sha256:" + "a" * 64
    assert execution["recompute"]["base_image_id"] == "sha256:" + "b" * 64
    assert execution["evaluation"]["artifact_id"] != execution["recompute"]["artifact_id"]
    assert len(list((store / "executions").glob("*.json"))) == 1
    shutil.rmtree(project)
    for purpose in ("evaluation", "recompute"):
        artifact = verify_module_artifact(store / "artifacts" / execution[purpose]["artifact_id"])
        assert artifact.manifest["configs"][REF]["settings"] == {}
        assert set(artifact.manifest["lock"]["providers"]) == {REF}
        assert "unused" not in json.dumps(artifact.manifest)


def test_repeated_prepare_reuses_matching_immutable_images(setup):
    first = prepare(setup)
    second = prepare(setup)
    assert first == second
    assert len(setup[2].builds) == 2


def test_prebuilt_evaluation_image_is_unwrapped_to_its_original_base(setup):
    catalog, selection, docker, store, _ = setup
    first = prepare(setup)
    second = prepare_metric_execution(catalog.root, selection, benchmark_image=first["evaluation"]["image_id"],
        reporting_image="reporting:local", store_root=store, runner=docker, catalog=catalog)
    assert second == first and len(docker.builds) == 2


def test_source_edit_after_selection_is_rejected_before_building(setup):
    (setup[-1] / "README.md").write_text("changed source\n")
    with pytest.raises(ConfigCompatibilityError, match="changed after"):
        prepare(setup)
    assert setup[2].builds == []


def test_non_control_source_change_after_config_bundle_freeze_is_rejected(setup):
    catalog, selection, _, _, project = setup
    bundle = SimpleNamespace(overlays=(("extensions/lock.json", json.dumps({"lock": selection.selected_lock})),))
    verify_metric_selection_bundle(bundle, selection)
    (project / "README.md").write_text("non-control source changed\n")
    changed = SimpleNamespace(providers=selection.providers, selected_lock=catalog.snapshot(provider_refs=[REF]).lock)
    with pytest.raises(ConfigCompatibilityError, match="changed after configuration bundling"):
        verify_metric_selection_bundle(bundle, changed)


def test_planning_performs_no_docker_or_filesystem_mutation(setup):
    _, selection, docker, store, _ = setup
    result = metric_execution_plan(selection, benchmark_image="benchmark:local", reporting_image="reporting:local")
    assert result["side_effects_performed"] is False and result["providers"] == [REF]
    assert not docker.calls and not store.exists()


def test_module_storage_follows_explicit_or_managed_data_root(tmp_path):
    assert module_store_root(tmp_path / "checkout", environment={}, runs_root=tmp_path / "data/runs") == tmp_path / "data/modules"
    assert module_store_root(tmp_path, environment={"OVLAB_MODULE_STORE": str(tmp_path / "custom")}) == tmp_path / "custom"


def test_replay_selects_exact_local_recorded_image_after_host_source_and_store_removal(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    shutil.rmtree(setup[-1])
    shutil.rmtree(setup[3])
    assert recorded_recompute_image(roots, str(run), runner=setup[2]) == execution["recompute"]["image_id"]
    assert recorded_recompute_image(roots, "12345678", runner=setup[2]) == execution["recompute"]["image_id"]


def test_replay_checks_plan_checksum_before_any_docker_call(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    (run / "plan.json").write_text('{"metadata": {}}')
    before = len(setup[2].calls)
    with pytest.raises(ConfigCompatibilityError, match="canonical metric execution plan"):
        recorded_recompute_image(roots, str(run), runner=setup[2])
    assert len(setup[2].calls) == before


@pytest.mark.parametrize("broken", ["metadata", "inventory"])
def test_corrupt_plan_or_inventory_types_fail_before_image_selection(setup, tmp_path, broken):
    roots, run = canonical(tmp_path, prepare(setup))
    if broken == "metadata":
        (run / "plan.json").write_text('{"metadata":null}')
        seal(run)
    else:
        (run / "integrity.json").write_text('{"algorithm":"sha256","files":null}')
    before = len(setup[2].calls)
    with pytest.raises(ConfigCompatibilityError, match="canonical metric execution plan"):
        recorded_recompute_image(roots, str(run), runner=setup[2])
    assert len(setup[2].calls) == before


def test_replay_missing_recorded_image_never_uses_current_reporting_image(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    del setup[2].images[execution["recompute"]["image_id"]]
    with pytest.raises(ConfigReferenceError, match="unavailable locally"):
        recorded_recompute_image(roots, str(run), runner=setup[2])


def test_historical_run_without_exact_module_lock_fails_clearly(setup, tmp_path):
    roots, run = canonical(tmp_path, prepare(setup))
    (run / "plan.json").write_text('{"metadata":{}}')
    seal(run)
    with pytest.raises(ConfigCompatibilityError, match="historical run.*no locked"):
        recorded_recompute_image(roots, str(run), runner=setup[2])


def test_replay_rejects_image_with_wrong_module_artifact(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    setup[2].images[execution["recompute"]["image_id"]]["Config"]["Labels"]["io.github.ovlab.module-artifact.sha256"] = "0" * 64
    with pytest.raises(ConfigCompatibilityError, match="exact selected metric artifact"):
        recorded_recompute_image(roots, str(run), runner=setup[2])


def test_launcher_uses_recorded_recompute_image_and_read_only_canonical_mount(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "docker-calls.jsonl"
    image = execution["recompute"]["image_id"]
    metadata = setup[2].images[image]
    docker = bin_dir / "docker"
    docker.write_text(f"#!{sys.executable}\n" + "import json,os,sys\n" +
        f"with open({str(calls)!r},'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n" +
        f"row={metadata!r}\n" +
        "if sys.argv[1]=='inspect': sys.exit(1)\n" +
        "if sys.argv[1]=='ps': sys.exit(0)\n" +
        "if sys.argv[1:3]==['image','inspect']:\n" +
        "    if '--format' in sys.argv:\n" +
        "        template=sys.argv[sys.argv.index('--format')+1]\n" +
        "        print('canonical-readonly-reporting-v2' if 'deployment.contract' in template else json.dumps(row))\n" +
        "else: print(json.dumps({'status':'success'}))\n")
    docker.chmod(0o755)
    result = subprocess.run([str(ROOT / "ovlab"), "report", "recompute", str(run), "--json"],
        env={**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "OVLAB_PYTHON": sys.executable,
             "OVLAB_RUNS_ROOT": str(roots), "OVLAB_REPORTING_IMAGE": "wrong-current-default:local"},
        text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "success"
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    executed = next(command for command in commands if command[0] == "run")
    assert image in executed and "wrong-current-default:local" not in executed
    assert "none" == executed[executed.index("--network") + 1]
    assert "--read-only" in executed
    assert f"type=bind,source={roots},target={roots},readonly" in executed
    assert not any("source=" + str(setup[3]) in item for item in executed)


def test_launcher_missing_locked_image_preserves_structured_json_failure(setup, tmp_path):
    execution = prepare(setup)
    roots, run = canonical(tmp_path, execution)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\nexit 1\n")
    docker.chmod(0o755)
    result = subprocess.run([str(ROOT / "ovlab"), "report", "recompute", str(run), "--json"],
        env={**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "OVLAB_PYTHON": sys.executable,
             "OVLAB_RUNS_ROOT": str(roots), "OVLAB_REPORTING_IMAGE": "wrong-current-default:local"},
        text=True, capture_output=True)
    assert result.returncode == 3
    error = json.loads(result.stdout)
    assert error["schema_version"] == "ovlab-cli-output/1.0.0"
    assert error["command"] == "report recompute" and error["status"] == "error"
    assert error["result"] is None
    assert "unavailable locally" in error["errors"][0]["message"]
    assert execution["recompute"]["image_id"] in error["errors"][0]["message"]
    assert "reporting" in result.stderr

