"""Local placement, saved jobs and the browser boundary use the same workflow planner."""
from copy import deepcopy
import fcntl
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from ovlab_benchctl.experiment_workflow import ExperimentWorkflow
from ovlab_benchctl.workflow_events import publish
from ovlab_benchctl.workflow_jobs import ACTIVE, WorkflowJobs
from ovlab_benchctl.workflow_plan import (
    ExperimentExecutionError, ExperimentSpecError, _apply_phase_config, _read_spec, _validate_node,
)
from ovlab_benchctl.workflow_server import Studio, browser_document
from ovlab_benchctl.workflow_targets import (
    apply_target, endpoint_port, resolve_target, target_environment, target_files,
)

ROOT = Path(__file__).resolve().parents[4]
WORKSTATION = ROOT / "examples/targets/workstation.yaml"
EXAMPLE = ROOT / "examples/experiments/openvla-eval.yaml"
PIPELINE = ROOT / "examples/experiments/plugin-pipeline-smoke.yaml"


def public_catalog():
    text = (ROOT / "code/apps/workflow-builder/catalog.js").read_text()
    return json.loads(text.split(" = ", 1)[1].rstrip(";\n"))


def test_target_is_separate_from_science_and_conflicts_are_explicit(tmp_path):
    env = {"OVLAB_DATA_ROOT": str(tmp_path)}
    source = _read_spec(EXAMPLE)
    before = deepcopy(source)
    plain = ExperimentWorkflow(ROOT, environment=env).plan(source)
    plan = ExperimentWorkflow(ROOT, environment=env, target=WORKSTATION).plan(source)
    assert source == before
    assert plain["spec_hash"] == plan["spec_hash"]
    assert "target" not in plain and plan["target"]["gpus"] == ["0"]
    left, right = [p["nodes"][0]["configuration"]["evaluate"] for p in (plain, plan)]
    assert left["compatibility"] == right["compatibility"]
    assert left["compatibility"]["status"] == "compatible"
    assert left["compatibility"]["episodes"] == 1
    assert len(left["compatibility"]["scientific_config_hash"]) == 64
    assert not list(tmp_path.iterdir())
    deployment = right["document"]["deployment"]
    assert deployment["execution"]["policy"]["endpoint"]["port"] == "auto"
    with pytest.raises(ExperimentSpecError, match="conflicts"):
        apply_target(plan["target"], right["document"], "evaluate", {})
    with pytest.raises(ExperimentSpecError, match="more GPUs"):
        apply_target(plan["target"], {"resources": {"gpu_count": 2}}, "train", {})


def test_studio_slots_may_narrow_the_declared_policy_choices():
    from ovlab_benchctl.errors import ConfigSchemaError
    from ovlab_benchctl.extensions import ExtensionCatalog

    catalog = ExtensionCatalog(ROOT, offline=True)
    root = catalog.project_root("openvla")
    manifest = catalog.project_manifest("openvla")
    provider = deepcopy(manifest["providers"]["lora"])
    manifest["studio"] = {"lora": {"quantization": ["none", "8bit"]}}
    catalog._validate_manifest("openvla", manifest, root)
    assert manifest["providers"]["lora"] == provider
    manifest["studio"]["lora"]["quantization"].append("2bit")
    with pytest.raises(ConfigSchemaError, match="unsupported studio slot"):
        catalog._validate_manifest("openvla", manifest, root)


def test_checkpoint_template_is_validated_and_bad_inputs_identify_the_wire():
    workflow = ExperimentWorkflow(ROOT, environment={})
    document = _read_spec(PIPELINE)
    evaluated = workflow.plan(document)["nodes"][-1]["configuration"]["evaluate"]
    assert evaluated["compatibility"]["status"] == "template"
    assert "scientific_config_hash" not in evaluated["compatibility"]
    document["children"][0]["config"] = {"evaluate": {
        "component_patches": {"benchmark": {"settings": {"task_indices": [9999]}}}}}
    with pytest.raises(ExperimentSpecError) as error:
        workflow.plan(document)
    assert error.value.node == document["children"][0]["id"]


def test_existing_checkpoint_requires_an_id_and_one_unambiguous_source():
    document = _read_spec(PIPELINE)
    evaluate = document["config"]["evaluate"]
    evaluate["checkpoint"] = "checkpoint-" + "0" * 32
    with pytest.raises(ExperimentSpecError, match="mutually exclusive"):
        _validate_node(document)
    del evaluate["checkpoint_from"]
    _validate_node(document)
    state = _apply_phase_config({}, document["config"], "")
    with pytest.raises(ExperimentSpecError, match="inherited"):
        _apply_phase_config(state, {"evaluate": {"checkpoint_from": ""}}, "child")
    evaluate["checkpoint"] = "../weights"
    with pytest.raises(ExperimentSpecError, match="immutable"):
        _validate_node(document)


def test_named_target_only_accepts_unambiguous_local_files(tmp_path):
    base = tmp_path / "configs/targets"
    base.mkdir(parents=True)
    (base / WORKSTATION.name).write_bytes(WORKSTATION.read_bytes())
    value = resolve_target(tmp_path, "workstation")
    for patch in ({"scheduler": "slurm"}, {"gpus": []}, {"gpus": ["0", "00"]}, {"gpus": ["0,1"]},
                  {"vram": {"require_free_gib": 0}}, {"vram": {"limit": 4}}, {"unknown": True}):
        with pytest.raises(ValueError):
            resolve_target(tmp_path, {**value, **patch})
    with pytest.raises(ExperimentSpecError, match="managed policy"):
        value["roles"]["policy"]["engine"] = "external"
        resolve_target(tmp_path, value)
    (base / "unsafe.yaml").symlink_to(WORKSTATION)
    with pytest.raises(ExperimentSpecError, match="unsafe"):
        target_files(tmp_path)


def test_vram_is_a_launch_check_with_both_numbers(tmp_path, monkeypatch):
    target = resolve_target(ROOT, WORKSTATION)
    env = {"OVLAB_DATA_ROOT": str(tmp_path)}
    seen = []

    def measure(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(stdout="16384\n")

    monkeypatch.setattr("ovlab_benchctl.workflow_targets.subprocess.run", measure)
    assert target_environment(target, env)["OVLAB_GPU_POOL"] == "0"
    assert seen == [] and "OVLAB_GPU_POOL" not in env
    with pytest.raises(ExperimentSpecError, match="16.000 GiB free, requires 18 GiB"):
        WorkflowJobs(ROOT, env).start({"target": target, "steps": [{}]})
    assert not list(tmp_path.iterdir())
    assert seen[0][:2] == ["nvidia-smi", "--id=0"]
    target["vram"]["require_free_gib"] = 16
    assert target_environment(target, env, admit=True)["OVLAB_REQUIRE_FREE_GIB"] == "16"


def test_auto_endpoint_is_allocated_only_while_launching(tmp_path):
    target = resolve_target(ROOT, WORKSTATION)
    config = {"document": {"deployment": {"profile": "example"}}}
    apply_target(target, config["document"], "evaluate", {})
    other = deepcopy(config)
    port = lambda c: c["document"]["deployment"]["execution"]["policy"]["endpoint"]["port"]
    with endpoint_port(config, {"OVLAB_ROLLOUT_WORKERS": "2"}, tmp_path):
        with endpoint_port(other, {}, tmp_path):
            assert port(other) not in (port(config), port(config) + 1)
            assert target["roles"]["policy"]["endpoint"]["port"] == "auto"


def test_browser_never_accepts_arbitrary_paths_providers_or_commands():
    catalog = public_catalog()
    for entry in catalog["workflows"]:
        browser_document(entry["document"], catalog)
    for patch in ({"deployment": {"execution": {"policy": {"executable": "program"}}}},
                  {"components": {"benchmark": "config/custom.yaml"}},
                  {"reporting": {"config": "/local/report.yaml"}},
                  {"other": {"artifact_path": "/host.sif"}}, {"command": ["ovlab"]},
                  {"resources": {"registry": "other"}}, {"nested": ["../../local"]}):
        doc = _read_spec(EXAMPLE)
        doc["config"]["evaluate"]["patch"].update(patch)
        with pytest.raises(ExperimentSpecError):
            browser_document(doc, catalog)


def test_studio_loopback_token_origin_and_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr("ovlab_benchctl.workflow_server.live_catalog", lambda root, env: public_catalog())
    with Studio(ROOT, environment={"OVLAB_DATA_ROOT": str(tmp_path)}) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, data=None, **extra):
            connection = HTTPConnection(*server.server_address, timeout=15)
            try:
                headers = {"Authorization": "Bearer " + server.token, "Origin": server.origin,
                           "Content-Type": "application/json", **extra}
                connection.request("POST" if data else "GET", path, json.dumps(data) if data else None, headers)
                response = connection.getresponse()
                assert response.getheader("Cache-Control") == "no-store"
                return response.status, json.loads(response.read())
            finally:
                connection.close()

        try:
            assert request("/api/catalog", Authorization="")[0] == 403
            assert request("/api/catalog", Host="example.org")[0] == 403
            assert request("/api/catalog")[0] == 200
            assert request("/api/plan", {"workflow": {}}, Origin="null")[0] == 403
            assert request("/api/plan", {"command": "run"})[0] == 400
            payload = {"workflow": _read_spec(EXAMPLE)}
            assert request("/api/plan", {**payload, "target": str(WORKSTATION)})[0] == 400
            status, plan = request("/api/plan", payload)
            assert status == 200 and plan["compatibility"][""]["episodes"] == 1
            payload["confirmation"] = plan["confirmation"]
            payload["workflow"]["id"] = "modified"
            status, error = request("/api/start", payload)
            assert status == 400 and "review" in error["error"]
            assert request("/api/jobs") == (200, [])
            assert not list(tmp_path.iterdir())
        finally:
            server.shutdown()
            thread.join()


def test_job_state_is_private_streamable_and_pid_reuse_is_safe(tmp_path):
    jobs = WorkflowJobs(ROOT, {"OVLAB_DATA_ROOT": str(tmp_path)})
    assert not jobs.base.is_relative_to(jobs.runs)
    job = "a" * 32
    directory = jobs.directory(job)
    directory.mkdir(parents=True)
    instance = "studio-test"
    row = {"job_id": job, "experiment_id": instance, "id": "test", "pid": os.getpid(),
           "host": socket.gethostname(), "start_ticks": "stale", "created_at": "today", "status": "running"}
    (directory / "job.json").write_text(json.dumps(row))
    (directory / "job.log").write_text("one\ntwo\n")
    assert jobs.cancel(job)["status"] == "lost"
    assert jobs.logs(job, lines=1) == ["two"]
    with pytest.raises(ExperimentSpecError):
        jobs.logs("../job")
    manifest = jobs.runs / instance / ".experiment"
    manifest.mkdir(parents=True)
    (manifest / "plan.json").write_text(json.dumps({"steps": [{"node": "", "phase": "train"}]}))
    (manifest / "result.json").write_text('{"nodes": {}}')
    path = manifest.parent / "train/run"
    path.mkdir(parents=True)
    (path / "metrics.jsonl").write_text('{"training_loss":1.5}\n{"training_loss":0.1}\n{"partial"')
    publish(manifest, "waiting_for_gpu", node="", phase="train")
    status = jobs.progress(job)
    assert status["steps"][0]["loss"] == [1.5, 0.1]
    assert status["events"][-1]["event"] == "waiting_for_gpu"


def test_supervisor_holds_one_studio_slot_and_rechecks_input_before_running(tmp_path):
    jobs = WorkflowJobs(ROOT, dict(os.environ, OVLAB_DATA_ROOT=str(tmp_path), OVLAB_RUNS_ROOT=str(tmp_path / "runs")))
    jobs.base.mkdir(mode=0o700)
    changed = tmp_path / "changed.json"
    changed.write_text("{}")
    plan = {"steps": [{}], "id": "test", "spec": str(changed)}
    lock = os.open(jobs.base, os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ExperimentExecutionError, match="already running"):
            jobs.start(plan, studio=True)
    finally:
        os.close(lock)
    job = jobs.start(plan, studio=True)["job_id"]
    for _ in range(100):
        row = jobs.status(job)
        if row["status"] not in ACTIVE:
            break
        time.sleep(0.1)
    assert row["status"] == "failed" and row["exit_code"]
    assert not jobs.runs.exists()
    assert jobs.logs(job)



def test_studio_verifies_wsl_destination_before_opening_private_url(monkeypatch, capsys):
    from ovlab_benchctl import workflow_server
    from ovlab_benchctl.workflow_editor import WorkflowEditorError

    monkeypatch.setattr(workflow_server, "live_catalog", lambda root, env: public_catalog())
    monkeypatch.setattr(workflow_server, "in_wsl", lambda: True)
    attempts, opened = [], []

    def probe(port, header, marker):
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            assert response.status == 200 and response.getheader(header) == marker
            attempts.append((port, marker))
            return len(attempts) == 2
        finally:
            connection.close()

    def browser(root, *, url):
        opened.append(url)
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow_server, "windows_reaches_session", probe)
    monkeypatch.setattr("ovlab_benchctl.workflow_editor.open_workflow_editor", browser)
    assert workflow_server.serve(ROOT) == {"status": "stopped"}
    assert len(attempts) == 2 and len(opened) == 1
    assert opened[0].startswith(f"http://127.0.0.1:{attempts[-1][0]}/#")
    assert all(marker not in opened[0] for _, marker in attempts)
    assert capsys.readouterr().err.count("Workflow Studio http:") == 1
    with pytest.raises(WorkflowEditorError, match="Another Windows service"):
        workflow_server.serve(ROOT, port=attempts[-1][0])
    assert len(opened) == 1 and "/#" not in capsys.readouterr().err


def test_training_target_preserves_gpu_pool_and_checks_every_device(monkeypatch):
    target = resolve_target(ROOT, {**resolve_target(ROOT, WORKSTATION), "gpus": ["3", "1"]})
    seen = []
    monkeypatch.setattr("ovlab_benchctl.workflow_targets.check_vram", lambda device, _: seen.append(device))
    env = target_environment(target, {}, admit=True)
    assert env["OVLAB_GPU_POOL"] == "3,1"
    assert seen == ["3", "1"]
    apply_target(target, {"resources": {"gpu_count": 2}}, "train", env)
    with pytest.raises(ExperimentSpecError, match="more GPUs"):
        apply_target(target, {"resources": {"gpu_count": 3}}, "train", env)
