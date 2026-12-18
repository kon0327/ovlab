"""One fixed evaluation grid across process failure, recovery and canonical assembly."""

from dataclasses import replace
import json
import multiprocessing
import os

import pytest

from helpers.metric_modules import standard_registry
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.paired_comparison import read_rollout_evidence
from ovlab_benchctl.strict_yaml import dumps
from ovlab_core.contracts import TaskId
from ovlab_runner import (
    ArtifactError, DeterministicClock, ExperimentRunner, FilesystemRolloutUnitStore,
    FilesystemRunArtifactStore, RunConfigurationSnapshot, plan_rollout_units, verify_run,
)
from ovlab_runner.artifacts.layout import run_key
from ovlab_runner.canonical_readers import sha256


def _plan():
    return runner_plan(
        selected_task_ids=(TaskId("mock-task-1"), TaskId("mock-task-0")),
        rollout_count_per_task=3, enabled_metric_ids=("task.success", "task.success_rate"),
        metadata={
            "benchmark_identity": {"plugin_id": "mock", "benchmark_id": "mock",
                                   "version": "1", "source_revision": "a" * 40},
            "benchmark_task_set": {"catalog_id": "fixture", "catalog_sha256": "b" * 64},
        },
    )


class _Benchmark(TrackingBenchmark):
    def _reset_episode(self, context):
        reset = super()._reset_episode(context)
        return replace(reset, metadata={"initial_state_id": f"reset-{context.task_id}-{context.seed}"})


class _Policy(TrackingPolicy):
    def rollout_identity(self):
        return {"checkpoint": "fixture"}

    def runtime_metadata(self):
        return {**self.rollout_identity(), "pid": os.getpid()}


def _runner(root):
    plan = _plan()
    configuration = dumps({
        "scientific_config_hash": "c" * 64, "execution_config_hash": "d" * 64,
        "scientific_config": {"components": {"benchmark": {"settings": {"fixture": True}}},
                              "benchmark_plugin": {"catalog_sha256": "b" * 64}},
    })
    return ExperimentRunner(
        plan, _Benchmark(task_count=2), _Policy(), FilesystemRunArtifactStore(root / "canonical"),
        clock=DeterministicClock(start=10**15), metric_registry=standard_registry(plan.enabled_metric_ids),
        configuration_snapshot=RunConfigurationSnapshot("kind: test\n", configuration, "c" * 64, "d" * 64),
    )


def _store(root, storage):
    return FilesystemRolloutUnitStore(root / "units", _plan(), execution_sha256="e" * 64, storage=storage)


def _worker(root, rank, barrier, storage):
    store = _store(root, storage)
    first, second = plan_rollout_units(_plan(), block_size=2)[rank::2]
    worker = _runner(root)
    predict = worker.policy._predict

    def synchronized_predict(observation):
        # Both processes have entered inference before either can finish its unit.
        worker.policy._predict = predict
        barrier.wait(timeout=30)
        return predict(observation)

    worker.policy._predict = synchronized_predict
    worker.run_unit(first, unit_store=store)
    if rank == 0:
        encode = store.codec.encode

        def interrupted_encode(trace, destination, *, archive=None):
            encode(trace, destination, archive=archive)
            # Abrupt worker loss after one of two traces, without cleanup handlers.
            os._exit(73)

        store.codec.encode = interrupted_encode
    _runner(root).run_unit(second, unit_store=store)


def _assemble(root, storage):
    runner = _runner(root)
    result = runner.run_from_units(_store(root, storage), block_size=2)
    assert runner.benchmark.reset_contexts == []
    path = root / "canonical" / run_key(str(runner.plan.run_context.run_id))
    assert verify_run(path)["verified_episode_count"] == 6
    evidence = read_rollout_evidence(path)
    for (task, index), row in zip(evidence.pairs, evidence.outcomes, strict=True):
        task_order = runner.plan.selected_task_ids.index(TaskId(task))
        seed = runner.plan.episode_seed(TaskId(task), task_order, index)
        assert row["episode_seed"] == seed and row["initial_state_id"] == f"reset-{task}-{seed}"
    assert [row["success"] for row in evidence.outcomes] == [False] * 3 + [True] * 3
    assert {task: next(r.value for r in results if r.metric_id == "task.success_rate")
            for task, results in result.items()} == {"mock-task-1": 0.0, "mock-task-0": 1.0}
    for episode in path.glob("tasks/*/episodes/*"):
        duration = json.loads((episode / "metadata.json").read_bytes())["result"]["duration_ns"]
        trace = json.loads((episode / "trace.json").read_bytes())
        assert duration == trace["metadata"]["episode_duration_monotonic_ns"]
        assert 0 < duration < trace["end_timestamp_ns"] - trace["start_timestamp_ns"]
    started = json.loads((path / "manifest.started.json").read_bytes())["rollout_units"]
    assert [unit["unit_id"] for unit in started["units"]] == [
        unit.unit_id for unit in plan_rollout_units(runner.plan, block_size=2)]
    # Worker PIDs belong to provenance. All episode traces, arrays and metrics must match exactly.
    return evidence.metric_input(), {p.relative_to(path): sha256(p) for p in (path / "tasks").rglob("*") if p.is_file()}


@pytest.mark.parametrize("storage", ("files", "packed"))
def test_parallel_worker_loss_retries_only_incomplete_unit_and_matches_serial_run(tmp_path, storage):
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    grid = plan_rollout_units(_plan(), block_size=2)
    for unit in grid:
        _runner(serial).run_unit(unit, unit_store=_store(serial, storage))

    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    workers = [context.Process(target=_worker, args=(parallel, rank, barrier, storage)) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=60)
        assert [worker.exitcode for worker in workers] == [73, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()

    store = _store(parallel, storage)
    partial = grid[2]
    partial_file = "traces.zip" if storage == "packed" else "0/trace.json"
    assert list(store.root.glob(f".{partial.unit_id}.*/unit/{partial_file}"))
    assert not store.verify(partial)
    with pytest.raises(ArtifactError, match="1 rollout units missing"):
        _runner(parallel).run_from_units(store, block_size=2)
    for unit in grid:
        before = store.evidence(unit)
        runner = _runner(parallel)
        runner.run_unit(unit, unit_store=store)
        if unit == partial:
            assert [c.rollout_index for c in runner.benchmark.reset_contexts] == [0, 1]
        else:
            assert runner.benchmark.reset_contexts == []
            assert before["runtime"]["policy"]["pid"] == workers[grid.index(unit) % 2].pid
            assert store.evidence(unit) == before
    assert _assemble(parallel, storage) == _assemble(serial, storage)
