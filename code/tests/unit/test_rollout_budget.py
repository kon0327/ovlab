"""Cost projections use the same sealed pilot and balanced task grid as paired comparison."""
from dataclasses import replace
import json

import pytest

from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.paired_comparison import read_rollout_evidence
from ovlab_benchctl.rollout_budget import estimate_rollout_budget
from ovlab_benchctl.strict_yaml import dumps
from ovlab_core.contracts import TaskId
from ovlab_runner import ArtifactError, DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore, RunConfigurationSnapshot
from ovlab_runner.artifacts.layout import run_key
from ovlab_runner.reporting import integrity_document


def _pilot(root, caps, *, workers=None):
    class Benchmark(TrackingBenchmark):
        def _list_tasks(self):
            return tuple(replace(t, suite_name=f"suite-{i}", metadata={"available_initial_state_count": i + 2})
                         for i, t in enumerate(super()._list_tasks()))

        def _reset_episode(self, context):
            result = super()._reset_episode(context)
            return replace(result, metadata={"initial_state_id": str(context.seed)})

    plan = runner_plan(selected_task_ids=(TaskId("mock-task-0"), TaskId("mock-task-1")), rollout_count_per_task=2,
                       enabled_metric_ids=(), metadata={
        "benchmark_identity": {"plugin_id": "test", "benchmark_id": "test", "version": "1", "source_revision": "a" * 40},
        "benchmark_task_set": {"catalog_id": "catalog", "catalog_sha256": "b" * 64},
        "policy_configuration": {"runtime": {"device_resource": "primary_gpu"}},
    })
    resolved = dumps({
        "scientific_config_hash": "c" * 64, "execution_config_hash": "d" * 64,
        "scientific_config": {"components": {"benchmark": {"type": "mock"}, "policy": {"provider": "mock"}},
                              "benchmark_plugin": {"catalog_sha256": "b" * 64}},
        "execution_config": {"gpu_count": 1, "gpu_model": "local"},
    })
    def runner(capabilities):
        class ConfiguredPolicy(TrackingPolicy):
            def _initialize(self, context):
                return replace(super()._initialize(context), metadata=capabilities)
        return ExperimentRunner(plan, Benchmark(task_count=2, maximum_steps=1), ConfiguredPolicy(horizon=3),
                                FilesystemRunArtifactStore(root), clock=DeterministicClock(),
                                configuration_snapshot=RunConfigurationSnapshot("kind: test\n", resolved, "c" * 64, "d" * 64))

    assembled = runner(caps)
    if workers is not None:
        from ovlab_runner import FilesystemRolloutUnitStore, plan_rollout_units
        store = FilesystemRolloutUnitStore(root / "units", plan, execution_sha256="e" * 64)
        for unit, worker in zip(plan_rollout_units(plan, block_size=2), workers, strict=True):
            runner(worker).run_unit(unit, unit_store=store)
        assembled.run_from_units(store, block_size=2)
    else:
        assembled.connect()
        assembled.run()
    path = root / run_key(str(plan.run_context.run_id))
    # Concurrent workers and interrupted runs need no shared clock. Include
    # a legacy trace whose raw timestamps have different time origins.
    for trace in path.glob("tasks/*/episodes/*/trace.json"):
        doc = json.loads(trace.read_text())
        context, meta = doc["episode_context"], doc["metadata"]
        duration = (int(context["task_id"][-1]) + 1 + 2 * context["rollout_index"]) * 10**9
        if context["rollout_index"]:
            meta.pop("episode_duration_monotonic_ns", None)
            meta.update(episode_started_wall_time_utc_ns=1, episode_ended_wall_time_utc_ns=1 + duration)
            doc["start_timestamp_ns"], doc["end_timestamp_ns"] = 1, 10**18
        else:
            meta["episode_duration_monotonic_ns"] = duration
        trace.write_text(json.dumps(doc))
    (path / "integrity.json").write_text(json.dumps(integrity_document(path)))
    return path


def test_budget_uses_verified_durations_per_task_and_records_policy_identity(tmp_path):
    path = _pilot(tmp_path, {
        "provider_identity": {"runtime": {"device": "cuda:1", "gpu_name": "example"}},
        "method_descriptor": {"scientific_identity_hash": "f" * 64, "base_model_identity": {
            "host_identity": {"checkpoint_id": "frozen", "checkpoint_sha256": "e" * 64},
            "host": {"action_head": {"type": "regression"}}}},
    })
    evidence = read_rollout_evidence(path)
    budget = estimate_rollout_budget(path, pairs=5, evidence=evidence)
    assert budget["status"] == "estimated" and budget["source_integrity_sha256"] == evidence.integrity_sha256
    assert (budget["requested_pairs"], budget["pairs"], budget["pilot_pairs"]) == (5, 6, 4)
    assert budget["device"] == "cuda:1" and budget["gpu_model"] == "example"
    assert budget["checkpoint_id"] == "frozen" and budget["checkpoint_sha256"] == "e" * 64
    assert budget["method_identity"] == "f" * 64 and budget["action_head_type"] == "regression"
    assert budget["prediction_horizons"] == [3]
    assert budget["tasks_exceeding_available_initial_states"] == ["mock-task-0"]
    for i, row in enumerate(budget["per_task"].values()):
        assert row["mean_episode_seconds"] == i + 2
        assert row["suite"] == f"suite-{i}" and row["maximum_episode_steps"] == 1
        assert row["planned_episodes"] == 3 and row["pilot_episodes"] == 2
    assert budget["estimated_gpu_hours"] == pytest.approx((2 + 3) * 3 / 3600)


@pytest.mark.parametrize("caps", [{}, {"runtime": {"device": "cpu"}},
                                  {"runtime": {"cuda_memory_after_load": {"device": "cuda", "status": "unavailable"}}}])
def test_configured_gpu_cannot_replace_runtime_evidence(tmp_path, caps):
    result = estimate_rollout_budget(_pilot(tmp_path, caps), pairs=20)
    assert result["status"] == "unavailable" and result["estimated_gpu_hours"] is None
    assert result["reason"] == "no_cuda_policy_evidence"


def test_recheck_consumed_files_and_reject_resealed_evidence(tmp_path):
    path = _pilot(tmp_path, {"runtime": {"cuda_memory_after_load": {"device": "cuda:0", "status": "available"}}})
    evidence = read_rollout_evidence(path)
    assert estimate_rollout_budget(path, pairs=4, evidence=evidence)["gpu_model"] == "local"
    trace = next(path.glob("tasks/*/episodes/*/trace.json"))
    doc = json.loads(trace.read_text())
    doc["metadata"]["episode_duration_monotonic_ns"] = -1
    trace.write_text(json.dumps(doc))
    with pytest.raises(ArtifactError, match="checksum"):
        estimate_rollout_budget(path, pairs=4, evidence=evidence)
    (path / "integrity.json").write_text(json.dumps(integrity_document(path)))
    with pytest.raises(ArtifactError, match="verified pilot"):
        estimate_rollout_budget(path, pairs=4, evidence=evidence)
    result = estimate_rollout_budget(path, pairs=4)
    assert result["reason"] == "missing_or_invalid_episode_wall_time" and result["estimated_gpu_hours"] is None


@pytest.mark.parametrize("pairs", (0, -1, 2.5, True))
def test_invalid_pair_count_rejected_before_io(tmp_path, pairs):
    with pytest.raises(ValueError, match="pair count"):
        estimate_rollout_budget(tmp_path, pairs=pairs)


def test_budget_uses_devices_that_executed_the_rollouts(tmp_path):
    cpu = {"runtime": {"device": "cpu"}}
    gpu = {"provider_identity": {"runtime": {"device": "cuda:0", "gpu_name": "A"}}}
    other = {"runtime": {"device": "cuda:1", "gpu_name": "A"}}
    # A CUDA assembler cannot make mixed CPU/GPU timings eligible.
    mixed = _pilot(tmp_path / "mixed", gpu, workers=(cpu, gpu))
    result = estimate_rollout_budget(mixed, pairs=4)
    assert result["reason"] == "no_cuda_policy_evidence" and result["estimated_gpu_hours"] is None
    parallel = _pilot(tmp_path / "parallel", cpu, workers=(gpu, other))
    result = estimate_rollout_budget(parallel, pairs=4)
    assert result["device"] == "cuda" and result["gpu_model"] == "A"
    assert result["estimated_gpu_hours"] == pytest.approx(10 / 3600)


@pytest.mark.parametrize("change", ["device", "range", "overlap"])
def test_worker_runtime_and_ranges_must_cover_the_verified_pilot(tmp_path, change):
    gpu = {"runtime": {"device": "cuda:0"}}
    path = _pilot(tmp_path, gpu, workers=(gpu, gpu))
    started = path / "manifest.started.json"
    document = json.loads(started.read_text())
    assembly = document["rollout_units"]
    first, second = assembly["units"]
    if change == "device":
        assembly["runtimes"][first["runtime_sha256"]]["policy_runtime"]["device"] = "cuda:1"
    elif change == "range":
        first["stop_index"] = 1
    else:
        second["task_id"] = first["task_id"]
    started.write_text(json.dumps(document))
    (path / "integrity.json").write_text(json.dumps(integrity_document(path)))
    with pytest.raises(ArtifactError, match="rollout worker"):
        estimate_rollout_budget(path, pairs=4)
