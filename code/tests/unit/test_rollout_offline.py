"""Reassemble fixed traces without a live policy, simulator, network or GPU."""
from dataclasses import replace
import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from helpers.metric_traces import synthetic_trace
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl import evaluation_execution as engines
from ovlab_benchctl import rollout_coordinator as coordinator
from ovlab_benchctl.command_protocol import classify
from ovlab_benchctl.rollout_assembly import recorded_connection
from ovlab_execution_sdk import Artifact, ExecutionCompatibilityError, LaunchRequest
from ovlab_metrics import MetricRegistry
from ovlab_runner import (ArtifactError, DeterministicClock, FilesystemRolloutUnitStore,
                          RunConfigurationSnapshot, preflight_components, verify_run)
from ovlab_runner.canonical_readers import plain
from ovlab_runner.execution import make_episode_context


@pytest.fixture
def saved(tmp_path, monkeypatch):
    plan = runner_plan(rollout_count_per_task=2, enabled_metric_ids=())
    benchmark, policy = TrackingBenchmark(), TrackingPolicy()
    registry = MetricRegistry()
    report = preflight_components(plan, benchmark._initialize(plan.run_context), policy._initialize(plan.run_context),
                                  benchmark._list_tasks(), registry)
    hashes = "scientific_config_hash: " + "a" * 64 + "\nexecution_config_hash: " + "b" * 64 + "\n"
    snapshot = RunConfigurationSnapshot("kind: test\n", hashes, "a" * 64, "b" * 64)
    resolved = SimpleNamespace(configuration_snapshot=lambda: snapshot,
                               reporting_settings=SimpleNamespace(failure_policy="warn"))
    from ovlab_benchctl.application import _Evaluation
    prepared = _Evaluation(plan, resolved, registry, tmp_path / "out", None, report)
    root = tmp_path / "store"
    root.mkdir()
    env = {"OVLAB_ROLLOUT_STORAGE": "packed", "OVLAB_ROLLOUT_WORKERS": "2", "OVLAB_ROLLOUT_STORE": str(root)}
    app = SimpleNamespace(repository_root=tmp_path, config_root=tmp_path, environment=env,
                          _prepare_evaluation=lambda *a, **k: prepared, _config_path=lambda p: p)
    monkeypatch.setattr("ovlab_benchctl.policy_execution_identity.policy_execution_identity", lambda *a, **k: "e"*64)
    launch = coordinator.RolloutLaunch(root, 1, (), ())
    _, units, store, sha = coordinator._bind_state(app, "config", launch, prepared, initialize=True)
    task = report.selected_tasks[0]
    from ovlab_execution_sdk import Endpoint
    endpoint = Endpoint("tcp", "127.0.0.1", 9999)
    handshake = {"protocol_version": endpoint.protocol, "model_identity": {"id": "sample"},
                 "normalization_identity": {}, "prompt_template_identity": {}, "action_codec_identity": {},
                 "runtime_versions": {"execution_policy_sha256": sha, "execution_service_persistent": "true",
                                       "deployment_execution_backend": '{"engine":"external"}'}}
    remote = {**handshake, "transport": endpoint.document(),
              "health_at_initialize": {"protocol_version": endpoint.protocol, "state": "ready", "pid": 42}}
    metadata = plain(report.metadata)
    metadata["policy_capabilities"]["remote_policy"] = remote
    runtime = {"policy": {"remote_policy": remote}, "connection_metadata": metadata}
    identity = {"benchmark": [report.benchmark_name, report.benchmark_version, {}],
                "policy": [report.policy_name, report.policy_version, handshake],
                "tasks": [{"id": str(task.task_id), "index": task.task_index, "name": task.task_name,
                           "suite": task.suite_name, "instruction": task.natural_language_instruction,
                           "maximum_steps": task.maximum_steps, "metadata": plain(task.metadata)}]}
    for i, unit in enumerate(units):
        ctx = make_episode_context(plan, task, 0, i, DeterministicClock())
        trace = synthetic_trace()
        steps = tuple(replace(step, run_id=ctx.run_id, task_id=ctx.task_id, episode_id=ctx.episode_id)
                      for step in trace.step_contexts)
        trace = replace(trace, episode_context=ctx, instruction_events=(ctx.initial_instruction,),
                        step_contexts=steps, metadata={"plan_hash": plan.hash})
        store.publish(unit, [trace], runtime=runtime, runtime_identity=identity)
    monkeypatch.setattr(coordinator, "_dispatch", lambda *args: pytest.fail("unexpected worker"))
    return app, prepared, store, units, runtime, identity


def test_complete_store_offline_even_without_endpoints(saved, monkeypatch):
    from ovlab_runner.artifacts import rollout_units

    checked = []
    verify = rollout_units.verify_inventory

    def track_inventory(path, *args, **kwargs):
        checked.append(path.name)
        return verify(path, *args, **kwargs)

    monkeypatch.setattr(rollout_units, "verify_inventory", track_inventory)
    app, prepared, store, units, *_ = saved
    launch = coordinator.RolloutLaunch.parse(app.environment)
    assert not launch.endpoints
    before = {p: p.stat().st_mtime_ns for p in store.root.rglob("*")}
    assert len([p for p in before if p.is_file()]) == 4
    for _ in range(2):
        coordinator.coordinate(app, launch, "config", None, None)
    # Two independent checks per unit, at evidence collection and at trace read.
    # A completed canonical run is verified independently on the second call.
    assert sorted(checked) == sorted([unit.unit_id for unit in units] * 2)
    run = launch.completed_run(prepared.root)
    assert verify_run(run)["verified_episode_count"] == 2
    assert json.loads((run / "manifest.started.json").read_text())["rollout_units"]["assembly"] == "offline"
    assert before == {p: p.stat().st_mtime_ns for p in store.root.rglob("*")}


def test_storage_is_per_unit_and_preserves_canonical_bytes(saved, tmp_path):
    app, prepared, packed, units, runtime, identity = saved
    files = FilesystemRolloutUnitStore(tmp_path / "legacy", prepared.plan, execution_sha256=packed.execution_sha256)
    for unit in units:
        files.publish(unit, packed.read(unit), runtime=runtime, runtime_identity=identity)
        with ZipFile(packed.root / unit.unit_id / "traces.zip") as archive:
            for name in archive.namelist():
                assert (files.root / unit.unit_id / name).read_bytes() == archive.read(name)
    # A change in placement or storage defaults must not invalidate committed work.
    app.environment["OVLAB_ROLLOUT_STORAGE"] = "files"
    coordinator.coordinate(app, coordinator.RolloutLaunch.parse(app.environment), "config", None, None)
    with pytest.raises(ExecutionCompatibilityError):
        coordinator.storage_mode({"OVLAB_ROLLOUT_STORAGE": "other"})
    assert coordinator.storage_mode({"SLURM_JOB_ID": "42"}) == "packed"


def test_incomplete_store_still_checks_other_units_before_dispatch(saved):
    app, prepared, store, units, *_ = saved
    path = store.root / units[1].unit_id
    path.rename(store.root / "held")
    assert store.pending_for_dispatch(units) == [1]
    (store.root / units[0].unit_id / "traces.zip").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError):
        coordinator.coordinate(app, coordinator.RolloutLaunch.parse(app.environment), "config", None, None)
    assert not (store.root.parent / "completed.json").exists()


def test_corrupt_store_never_falls_back_to_live_execution(saved):
    app, prepared, store, units, *_ = saved
    app.environment["OVLAB_ROLLOUT_ASSEMBLY_ONLY"] = "1"
    (store.root / units[1].unit_id / "traces.zip").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="size|checksum"):
        coordinator.coordinate(app, coordinator.RolloutLaunch.parse(app.environment), "config", None, None)
    assert not prepared.root.exists()


def test_missing_unit_is_the_only_fallback(saved):
    app, _, store, units, *_ = saved
    (store.root / units[0].unit_id).rename(store.root / "held")
    launch = coordinator.RolloutLaunch.parse(app.environment)
    with pytest.raises(ExecutionCompatibilityError, match="require TCP"):
        coordinator.coordinate(app, launch, "config", None, None)
    app.environment["OVLAB_ROLLOUT_ASSEMBLY_ONLY"] = "1"
    with pytest.raises(coordinator.RolloutWorkersRequired) as pending:
        coordinator.coordinate(app, launch, "config", None, None)
    assert classify(pending.value) == (76, "rollout_workers_required")


@pytest.mark.parametrize("change", ["policy", "artifact", "task", "handshake"])
def test_worker_identity_cannot_drift(saved, change):
    _, prepared, _, _, runtime, identity = saved
    if change == "task":
        identity["tasks"][0]["id"] = "stale"
    if change == "handshake":
        runtime["policy"]["remote_policy"]["method"] = "other"
    with pytest.raises(ExecutionCompatibilityError):
        recorded_connection(prepared.declaration, prepared.plan, identity, [runtime],
                            policy_sha256=("a" if change == "policy" else "e")*64,
                            expected_backend='{"engine":"other"}' if change == "artifact" else None)


@pytest.mark.parametrize("exit_code", [0, 76, 6])
def test_engine_probes_benchmark_before_services(saved, monkeypatch, exit_code):
    app, *_ = saved
    launch = coordinator.RolloutLaunch.parse(app.environment)
    request = LaunchRequest("test", Artifact("oci", "sha256:" + "f"*64), ("ovlab", "_native-run"))
    policy = SimpleNamespace(environment={"OVLAB_EXECUTION_BACKEND": '{"engine":"external"}'})
    def execute(probe, **kwargs):
        assert probe.environment["OVLAB_ROLLOUT_ASSEMBLY_ONLY"] == "1"
        assert probe.environment["OVLAB_ROLLOUT_POLICY_BACKEND"] == policy.environment["OVLAB_EXECUTION_BACKEND"]
        return SimpleNamespace(returncode=exit_code)
    monkeypatch.setattr(engines, "run_job", execute)
    def attempt():
        return engines._try_assembly(launch, request, [(None, policy, None)], {}, {})
    if exit_code == 6:
        with pytest.raises(engines.EvaluationDeploymentError):
            attempt()
    else:
        assert (attempt() is None) == (exit_code == 76)
    assert "OVLAB_ROLLOUT_ASSEMBLY_ONLY" not in request.environment


def test_offline_preserves_evidence_across_worker_placement_and_processes(saved):
    from copy import deepcopy
    from helpers.benchmark_placement import AssignedBenchmark

    _, prepared, _, _, runtime, identity = saved
    runtimes = [deepcopy(runtime), deepcopy(runtime)]
    for index, row in enumerate(runtimes):
        remote = row["policy"]["remote_policy"]
        remote["transport"]["port"] = 9010 + index
        remote["health_at_initialize"]["pid"] = 50 + index
        remote["runtime_versions"]["deployment_execution_backend"] = json.dumps({
            "engine": "external", "scheduler_gpu": {"selected": str(index)}})
        row["connection_metadata"]["benchmark_capabilities"].update(lane=index, version="v1")
    before = deepcopy(runtimes)
    report = recorded_connection(prepared.declaration, prepared.plan, identity, runtimes,
                                 policy_sha256="e"*64, benchmark_identity=AssignedBenchmark().runtime_identity)
    assert runtimes == before
    assert "lane" not in report.metadata["benchmark_capabilities"]
    assert report.metadata["benchmark_capabilities"]["version"] == "v1"
    assert plain(report.metadata["policy_capabilities"]["remote_policy"]) == identity["policy"][2]
    with pytest.raises(ExecutionCompatibilityError, match="disagree"):
        recorded_connection(prepared.declaration, prepared.plan, identity, runtimes, policy_sha256="e"*64)


@pytest.mark.parametrize("change", ["connection", "benchmark", "policy", "bad_type", "contexts",
                                    "samples", "handshake", "benchmark_drift", "policy_drift", "runtime",
                                    "invalid_pid", "invalid_port", "protocol"])
def test_offline_rejects_incomplete_or_inconsistent_second_worker(saved, change):
    from copy import deepcopy

    _, prepared, _, _, runtime, identity = saved
    second = deepcopy(runtime)
    fields = second["connection_metadata"]
    if change == "connection":
        del second["connection_metadata"]
    if change in ("benchmark", "policy"):
        del fields[change + "_capabilities"]
    if change == "bad_type":
        fields["benchmark_capabilities"] = []
    if change == "contexts":
        fields["metric_task_contexts"] = {}
    if change == "samples":
        del fields["metric_runtime_samples_are_conditional"]
    if change == "handshake":
        fields["policy_capabilities"]["remote_policy"] = {}
    if change == "invalid_pid":
        second["policy"]["remote_policy"]["health_at_initialize"]["pid"] = False
    if change == "invalid_port":
        second["policy"]["remote_policy"]["transport"]["port"] = -1
    if change == "protocol":
        second["policy"]["remote_policy"]["transport"]["protocol"] = "other"
    if change in ("benchmark_drift", "policy_drift"):
        fields[change.split("_")[0] + "_capabilities"]["version"] = "modified"
    if change == "runtime":
        second["policy_runtime"] = {"device": "cuda:7"}
    with pytest.raises(ExecutionCompatibilityError):
        recorded_connection(prepared.declaration, prepared.plan, identity, [runtime, second], policy_sha256="e"*64)


@pytest.mark.parametrize("key", ["policy_capabilities", "benchmark_capabilities"])
def test_offline_never_fills_missing_fields_from_declaration(saved, key):
    _, prepared, _, _, runtime, identity = saved
    del runtime["connection_metadata"][key]
    with pytest.raises(ExecutionCompatibilityError):
        recorded_connection(prepared.declaration, prepared.plan, identity, [runtime], policy_sha256="e"*64)


def test_offline_rejects_consistently_incomplete_handshake(saved):
    _, prepared, _, _, runtime, identity = saved
    del runtime["policy"]["remote_policy"]["model_identity"]
    del identity["policy"][2]["model_identity"]
    with pytest.raises(ExecutionCompatibilityError, match="incomplete stored policy handshake"):
        recorded_connection(prepared.declaration, prepared.plan, identity, [runtime], policy_sha256="e"*64)


def test_offline_keeps_stable_provider_identity_and_separates_worker_observations(saved):
    from copy import deepcopy
    from ovlab_core.policy_evidence import policy_evidence

    _, prepared, _, _, runtime, identity = saved
    workers = [deepcopy(runtime), deepcopy(runtime)]
    for index, row in enumerate(workers):
        caps = row["connection_metadata"]["policy_capabilities"]
        caps["rollout_evidence"] = row["policy_runtime"] = policy_evidence(
            device=f"cuda:{index}", gpu_model=f"model-{index}", checkpoint_id="frozen",
        )
        caps["rollout_observations"] = {"cold_load_seconds": index, "memory_bytes": index * 10}
    original = deepcopy(workers)
    report = recorded_connection(prepared.declaration, prepared.plan, identity, workers, policy_sha256="e"*64)
    caps = report.metadata["policy_capabilities"]
    assert caps["rollout_evidence"] == policy_evidence(device="cuda", checkpoint_id="frozen")
    assert "rollout_observations" not in caps
    assert workers == original
    workers[1]["policy_runtime"]["checkpoint_id"] = "other"
    with pytest.raises(ExecutionCompatibilityError, match="identities disagree"):
        recorded_connection(prepared.declaration, prepared.plan, identity, workers, policy_sha256="e"*64)
    workers[1]["policy_runtime"]["device"] = "cuda:-1"
    with pytest.raises(ExecutionCompatibilityError, match="rollout_evidence.device"):
        recorded_connection(prepared.declaration, prepared.plan, identity, workers, policy_sha256="e"*64)
