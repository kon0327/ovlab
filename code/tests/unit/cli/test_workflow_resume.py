"""Resumption validates canonical evidence before making any graph changes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers.contexts import make_run_context
from helpers.metric_modules import standard_registry
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.experiment_workflow import (
    ExperimentExecutionError, ExperimentIntegrityError, ExperimentSpecError, ExperimentWorkflow,
)
from ovlab_runner import DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore, RunConfigurationSnapshot


ROOT = Path(__file__).resolve().parents[4]


def _canonical_evaluation(parent, node):
    run_id = f"eval-{node}_2026-11-30_12-00-00_12345678"
    plan = runner_plan(run_context=make_run_context(run_id=run_id))
    artifacts = FilesystemRunArtifactStore(parent)
    runner = ExperimentRunner(
        plan, TrackingBenchmark(maximum_steps=2), TrackingPolicy(), artifacts,
        metric_registry=standard_registry(), clock=DeterministicClock(),
        configuration_snapshot=RunConfigurationSnapshot(
            'schema_version: "0.1.0"\nkind: scientific_experiment\n',
            "scientific_config_hash: " + "a"*64 + "\nexecution_config_hash: " + "b"*64 + "\n",
            "a"*64, "b"*64))
    runner.connect()
    runner.run()
    return str(artifacts._run_path(run_id))


def _response(result):
    return SimpleNamespace(returncode=0, stdout=json.dumps({"status": "success", "result": result}))


@pytest.fixture
def graph(monkeypatch, tmp_path):
    source = tmp_path / "workflow.json"
    source.write_text(json.dumps({
        "schema_version": "ovlab.experiment/v1", "kind": "workflow", "id": "resume-test", "name": "Resume",
        "reporting": {"config": "module://reports-standard/report/workflow.yaml"},
        "config": {"evaluate": {"profile": "examples/experiments/mock-smoke.yaml"}},
        "children": [
            {"id": "a", "execute": ["evaluate"]},
            {"id": "b", "execute": ["evaluate"], "depends_on": [{"node": "a", "phase": "evaluate"}]},
        ],
    }))
    calls = []
    state = SimpleNamespace(source=source, calls=calls, fail=("_native-run", "b"))

    def invoke(command, *, env, **kwargs):
        node = env["OVLAB_EXPERIMENT_NODE"]
        calls.append((command[1], node, env))
        if (command[1], node) == state.fail:
            raise RuntimeError("interruption")
        if command[1] == "_native-run":
            parent = state.manifest.parent / "evaluate" / node
            return _response({"run_path": _canonical_evaluation(parent, node)})
        return _response({"status": "completed"})

    def created(instance):
        state.instance = instance
        state.manifest = tmp_path / "runs" / instance / ".experiment"
        assert json.loads((state.manifest / "result.json").read_text())["status"] == "running"
        assert not calls

    state.workflow = ExperimentWorkflow(ROOT, environment={"OVLAB_DATA_ROOT": str(tmp_path)}, runner=invoke)
    state.workflow.on_created = created
    monkeypatch.setattr(state.workflow, "_publish_overview", lambda *args: None)
    return state


def _interrupt(graph):
    with pytest.raises(RuntimeError, match="interruption"):
        graph.workflow.run(graph.source, max_workers=3)
    graph.source.unlink()
    graph.fail = None


def test_resume_verifies_finished_evidence_and_skips_successes(graph):
    _interrupt(graph)
    plan = graph.manifest / "plan.json"
    original = plan.read_bytes()
    result = graph.manifest / "result.json"
    saved = result.read_bytes()
    preview = graph.workflow.resume(graph.instance, dry_run=True)
    assert preview["pending_steps"] == [{"node": "b", "phase": "evaluate"}]
    assert preview["execution"]["max_workers"] == 3
    assert result.read_bytes() == saved
    restored = graph.workflow.resume(graph.instance.split("_")[-1], sequential=True)
    assert restored["execution"]["max_workers"] == 1
    assert restored["status"] == "completed"
    assert restored["previous_attempts"][0]["failure"]["message"] == "interruption"
    assert plan.read_bytes() == original
    assert graph.workflow.verify(graph.instance)["status"] == "verified"
    count = len(graph.calls)
    assert graph.workflow.resume(graph.manifest.parent) == restored
    assert len(graph.calls) == count
    assert [node for cmd, node, _ in graph.calls if cmd == "_native-run"] == ["a", "b", "b"]


def test_crash_before_scheduler_collection_and_report_retry(graph):
    graph.fail = ("report", "a")
    _interrupt(graph)
    path = graph.manifest / "result.json"
    state = json.loads(path.read_text())
    state.update(status="running", nodes={})
    path.write_text(json.dumps(state))
    assert graph.workflow.resume(graph.instance)["status"] == "completed"
    assert [(cmd, node) for cmd, node, _ in graph.calls][:4] == [
        ("_native-run", "a"), ("report", "a"), ("report", "a"), ("_native-run", "b")
    ]


def test_exclusive_lock_and_tampering_are_checked_before_writes(graph):
    from ovlab_benchctl.workflow_resume import workflow_lock

    _interrupt(graph)
    with workflow_lock(graph.workflow, graph.manifest):
        with pytest.raises(ExperimentExecutionError, match="already running"):
            graph.workflow.resume(graph.instance)
    result = graph.manifest / "result.json"
    original = result.read_bytes()
    plan = graph.manifest / "plan.json"
    saved = plan.read_bytes()
    plan.write_text(json.dumps({**json.loads(saved), "id": "other"}))
    with pytest.raises(ExperimentIntegrityError, match="identity"):
        graph.workflow.resume(graph.instance)
    plan.write_bytes(saved)
    child = Path(json.loads(original)["nodes"]["a"]["evaluate"]["run_path"])
    marker = child / "manifest.completed.json"
    marker.write_bytes(marker.read_bytes() + b"\n")
    with pytest.raises(ExperimentIntegrityError, match="evidence"):
        graph.workflow.resume(graph.instance)
    assert result.read_bytes() == original
    assert len(graph.calls) == 3


def test_rollout_resume_keeps_shard_boundaries_but_allows_worker_placement(graph):
    env = graph.workflow.environment
    env.update(OVLAB_ROLLOUT_WORKERS="2", OVLAB_ROLLOUT_BLOCK_SIZE="4")
    _interrupt(graph)
    old_store = graph.calls[-1][2]["OVLAB_ROLLOUT_STORE"]
    env.clear()
    env["OVLAB_DATA_ROOT"] = str(graph.source.parent)
    assert graph.workflow.resume(graph.instance, dry_run=True)["rollouts"] == {"workers": 2, "block_size": 4}
    env["OVLAB_ROLLOUT_BLOCK_SIZE"] = "2"
    with pytest.raises(ExperimentSpecError, match="block size"):
        graph.workflow.resume(graph.instance)
    env.pop("OVLAB_ROLLOUT_BLOCK_SIZE")
    env["OVLAB_ROLLOUT_WORKERS"] = "3"
    assert graph.workflow.resume(graph.instance)["status"] == "completed"
    child_env = graph.calls[3][2]
    assert child_env["OVLAB_ROLLOUT_STORE"] == old_store
    assert child_env["OVLAB_ROLLOUT_WORKERS"] == "3"
    assert child_env["OVLAB_ROLLOUT_BLOCK_SIZE"] == "4"


def test_resume_periodic_train_only_in_original_scope(graph, monkeypatch):
    workflow = graph.workflow
    source = json.loads(graph.source.read_text())
    source.update(config={"train": {"profile": "test.yaml"}}, children=[{"id": "a", "execute": ["train"]}])
    graph.source.write_text(json.dumps(source))
    profile = {"id": "resume-test", "checkpointing": {"save_strategy": "periodic", "every_steps": 1}}
    monkeypatch.setattr(workflow, "_resolved_config", lambda *args: {"document": profile})
    commands = []

    def invoke(command, *, env, **kwargs):
        if command[1] != "train":
            return _response({})
        commands.append(command)
        parent = graph.manifest.parent / "train" / "a"
        run = parent / "periodic"
        if len(commands) == 1:
            run.mkdir(parents=True)
            plan = {"scientific": {"profile": profile, "output": profile["checkpointing"]}}
            (run / "training-plan.json").write_text(json.dumps(plan))
            (run / "provenance.json").write_text(json.dumps({"run_id": run.name, "experiment_scope": {
                "node_path": "a", "experiment_id": graph.instance}}))
            raise RuntimeError("interruption")
        (run / "manifest.json").write_text("{}")
        return _response({"host_path": str(run)})

    workflow.runner = invoke
    _interrupt(graph)
    assert workflow.resume(graph.instance, dry_run=True)["resume_training"] == {"a": "periodic"}
    assert workflow.resume(graph.instance)["status"] == "completed"
    assert "--resume-run" not in commands[0]
    assert commands[1][-3:] == ["--resume-run", "periodic", "--json"]


def test_legacy_or_orphaned_eval_is_not_blindly_duplicated(graph):
    _interrupt(graph)
    result = graph.manifest / "result.json"
    saved = result.read_bytes()
    state = json.loads(saved)
    state.pop("plan_sha256")
    result.write_text(json.dumps(state))
    with pytest.raises(ExperimentIntegrityError, match="legacy"):
        graph.workflow.resume(graph.instance)
    state = json.loads(saved)
    state["nodes"] = {}
    result.write_text(json.dumps(state))
    next((graph.manifest / "receipts").glob("evaluate-*.json")).unlink()
    with pytest.raises(ExperimentIntegrityError, match="refusing to duplicate"):
        graph.workflow.resume(graph.instance)
    assert len(graph.calls) == 3


def test_rejects_late_sharding(graph):
    _interrupt(graph)
    graph.workflow.environment["OVLAB_ROLLOUT_WORKERS"] = "2"
    with pytest.raises(ExperimentSpecError, match="sharding"):
        graph.workflow.resume(graph.instance)
    graph.workflow.environment["OVLAB_ROLLOUT_WORKERS"] = "65"
    with pytest.raises(ExperimentSpecError, match="64"):
        graph.workflow.resume(graph.instance)


def test_completed_train_without_receipt_must_be_sealed_and_periodic(tmp_path):
    from ovlab_benchctl.workflow_resume import _periodic_run
    from ovlab_core.experiment_scope import ExperimentScope

    scope = ExperimentScope("study")
    child = tmp_path / "train-1"
    child.mkdir()
    profile = {"id": "test"}
    output = {"save_strategy": "final"}
    scientific = {"profile": profile, "output": output}
    plan = child / "training-plan.json"
    plan.write_text(json.dumps({"scientific": scientific}))
    (child / "provenance.json").write_text(json.dumps({
        "run_id": child.name, "experiment_scope": {"experiment_id": "study", "node_path": ""},
    }))
    (child / "result.json").write_text(json.dumps({"status": "completed"}))
    calls = []
    verifier = SimpleNamespace(_verify_run=lambda path, phase: calls.append((path, phase)))
    with pytest.raises(ExperimentIntegrityError, match="incomplete training finalization"):
        _periodic_run(verifier, scope, tmp_path, profile)
    (child / "manifest.json").write_text("{}")
    with pytest.raises(ExperimentIntegrityError, match="refusing to retrain"):
        _periodic_run(verifier, scope, tmp_path, profile)
    output.update(save_strategy="periodic", every_steps=1)
    plan.write_text(json.dumps({"scientific": scientific}))
    assert _periodic_run(verifier, scope, tmp_path, profile) == child.name
    assert calls == [(child, "train")]
    with pytest.raises(ExperimentIntegrityError, match="training identity"):
        _periodic_run(verifier, scope, tmp_path, {"id": "different"})


def test_completed_shard_run_can_reenter_coordinator_after_parent_crash(graph):
    graph.workflow.environment["OVLAB_ROLLOUT_WORKERS"] = "2"
    graph.fail = ("report", "a")
    _interrupt(graph)
    result = graph.manifest / "result.json"
    state = json.loads(result.read_text())
    run_id = state["nodes"]["a"]["evaluate"]["run_id"]
    state["nodes"] = {}
    result.write_text(json.dumps(state))
    next((graph.manifest / "receipts").glob("evaluate-*.json")).unlink()
    store = Path(graph.calls[0][2]["OVLAB_ROLLOUT_STORE"])
    store.mkdir(parents=True)
    (store / "state.json").write_text(json.dumps({"run_id": "unrelated", "block_size": 1}))
    with pytest.raises(ExperimentIntegrityError, match="refusing to duplicate"):
        graph.workflow.resume(graph.instance)
    (store / "state.json").write_text(json.dumps({"run_id": run_id, "block_size": 1}))
    preview = graph.workflow.resume(graph.instance, dry_run=True)
    assert preview["pending_steps"][0] == {"node": "a", "phase": "evaluate"}


def test_cli_can_plan_resubmit_and_check_original_digest(graph, monkeypatch):
    from ovlab_benchctl.command_parser import build_parser, dispatch

    _interrupt(graph)
    monkeypatch.setenv("OVLAB_DATA_ROOT", graph.workflow.environment["OVLAB_DATA_ROOT"])
    monkeypatch.delenv("OVLAB_RUNS_ROOT", raising=False)
    monkeypatch.delenv("OVLAB_EXPORTS_ROOT", raising=False)
    plan = dispatch(build_parser().parse_args(["run", "--plan", "--resume", graph.instance]))[0]
    assert [step["node"] for step in plan["pending_steps"]] == ["b"]
    dry = dispatch(build_parser().parse_args([
        "slurm", "submit", "--resume", graph.instance, "--time", "01:00:00", "--max-segments", "2", "--dry-run",
    ]))[0]
    assert dry["config"]["resume"] == graph.instance
    assert dry["config"]["plan_sha256"] == plan["source_plan_sha256"]
    with pytest.raises(ExperimentIntegrityError, match="submitted graph"):
        graph.workflow.resume(graph.instance, expected_plan_sha256="b" * 64)
    assert graph.workflow.resume(graph.instance, expected_plan_sha256=dry["config"]["plan_sha256"])["status"] == "completed"


def test_compose_shards_rejected_before_upstream_training(tmp_path):
    workflow = ExperimentWorkflow(ROOT, environment={"OVLAB_DATA_ROOT": str(tmp_path), "OVLAB_ROLLOUT_WORKERS": "2"})
    with pytest.raises(ExperimentSpecError, match="TCP policy endpoint"):
        workflow.run("examples/experiments/plugin-pipeline-smoke.yaml")
    assert not list(tmp_path.iterdir())
