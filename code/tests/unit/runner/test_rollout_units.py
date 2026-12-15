from dataclasses import replace

import pytest

from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_core.contracts import TaskId
from ovlab_runner import (
    ArtifactError, DeterministicClock, ExperimentExecutionError, ExperimentRunner, FilesystemRolloutUnitStore,
    FilesystemRunArtifactStore, InMemoryRunArtifactStore, RunConfigurationSnapshot, RunnerError, RunnerState,
    plan_rollout_units, verify_run,
)
from ovlab_runner.artifacts.layout import run_key


def _runner(plan, *, failures=False):
    class FailingPolicy(TrackingPolicy):
        def _predict(self, observation):
            raise RuntimeError("policy unavailable")

    return ExperimentRunner(
        plan, TrackingBenchmark(task_count=2), FailingPolicy() if failures else TrackingPolicy(),
        InMemoryRunArtifactStore(), clock=DeterministicClock(),
    )


def _episode_identity(trace):
    episode = trace.episode_context
    return (episode.run_id, episode.task_id, episode.rollout_index, episode.episode_id,
            episode.seed, episode.initial_instruction.instruction_id, trace.terminal_status)


def test_units_preserve_full_run_episode_identities_in_any_execution_order():
    plan = runner_plan(
        selected_task_ids=(TaskId("mock-task-1"), TaskId("mock-task-0")),
        rollout_count_per_task=3, enabled_metric_ids=(),
    )
    units = plan_rollout_units(plan, block_size=2)
    assert tuple((unit.task_order_index, unit.start_index, unit.stop_index) for unit in units) == (
        (0, 0, 2), (0, 2, 3), (1, 0, 2), (1, 2, 3),
    )
    assert len({unit.unit_id for unit in units}) == len(units)
    assert units == plan_rollout_units(plan, block_size=2)

    whole = _runner(plan)
    whole.connect()
    whole.run()
    full_traces = whole.store.runs["runner-test"]["episodes"].values()
    expected = {_episode_identity(episode["trace"]) for episode in full_traces}
    actual = set()
    for unit in reversed(units):
        worker = _runner(plan)
        actual.update(_episode_identity(trace) for trace in worker.run_unit(unit))
        assert worker.state is RunnerState.COMPLETED
        assert worker.benchmark.closed and worker.policy.closed
        assert worker.store.runs == {}
    assert actual == expected


def test_unit_rejects_different_plan_or_forged_coordinates_before_connecting():
    plan = runner_plan(rollout_count_per_task=3, enabled_metric_ids=())
    unit, *_ = plan_rollout_units(plan, block_size=2)
    worker = _runner(plan)
    for invalid in (
        replace(unit, task_order_index=1), replace(unit, stop_index=4),
        replace(unit, plan_hash=replace(plan, base_episode_seed=1).hash),
    ):
        with pytest.raises(RunnerError):
            worker.run_unit(invalid)
    assert worker.state is RunnerState.CREATED
    assert worker.benchmark.event_log == []
    assert worker.policy.event_log == []
    with pytest.raises(RunnerError, match="positive integer"):
        plan_rollout_units(plan, block_size=True)


def test_failed_episode_does_not_complete_or_publish_partial_unit():
    plan = runner_plan(rollout_count_per_task=2, enabled_metric_ids=())
    unit, = plan_rollout_units(plan, block_size=2)
    worker = _runner(plan, failures=True)
    with pytest.raises(ExperimentExecutionError, match="episode failed in rollout unit"):
        worker.run_unit(unit)
    assert worker.state is RunnerState.FAILED
    assert worker.benchmark.closed and worker.policy.closed
    assert worker.store.runs == {}


def test_rollout_resume_reuses_verified_units_and_publishes_canonical_run(tmp_path, monkeypatch):
    plan = runner_plan(rollout_count_per_task=3, enabled_metric_ids=())
    first, last = plan_rollout_units(plan, block_size=2)
    units = FilesystemRolloutUnitStore(tmp_path / "units", plan, execution_sha256="c" * 64)
    assert not units.verify(first)
    assert len(_runner(plan).run_unit(first, unit_store=units)) == 2
    changed = FilesystemRolloutUnitStore(tmp_path / "units", plan, execution_sha256="d" * 64)
    with pytest.raises(ArtifactError, match="another execution identity"):
        changed.read(first)
    skipped = _runner(plan, failures=True)
    assert len(skipped.run_unit(first, unit_store=units)) == 2
    assert skipped.benchmark.reset_contexts == []
    with pytest.raises(ArtifactError, match="1 rollout units missing"):
        _runner(plan).run_from_units(units, block_size=2)
    _runner(plan).run_unit(last, unit_store=units)

    canonical = tmp_path / "canonical"
    interrupted = _runner(plan)
    interrupted.store = FilesystemRunArtifactStore(canonical)

    def interrupt(_trace):
        raise KeyboardInterrupt

    monkeypatch.setattr(interrupted, "_evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        interrupted.run_from_units(units, block_size=2)
    assert list(canonical.iterdir()) == []

    wrong_assembler = _runner(plan)
    wrong_assembler.store = FilesystemRunArtifactStore(canonical)
    wrong_assembler.policy.runtime_metadata = lambda: {"revision": "other"}
    with pytest.raises(ArtifactError, match="assembler runtime identity differs"):
        wrong_assembler.run_from_units(units, block_size=2)
    assert list(canonical.iterdir()) == []

    publication = _runner(plan)
    publication.store = FilesystemRunArtifactStore(canonical)
    hashes = "scientific_config_hash: " + "a" * 64 + "\nexecution_config_hash: " + "b" * 64 + "\n"
    publication.configuration_snapshot = RunConfigurationSnapshot("kind: test\n", hashes, "a" * 64, "b" * 64)
    publication.run_from_units(units, block_size=2)
    assert publication.benchmark.reset_contexts == []
    verified = verify_run(canonical / run_key(str(plan.run_context.run_id)))
    assert verified["integrity"] == "verified"
    assert verified["verified_episode_count"] == 3

    episode = tmp_path / "units" / first.unit_id / "0" / "trace.json"
    episode.write_text("{}")
    with pytest.raises(ArtifactError, match="checksum|size"):
        units.verify(first)


def test_assembly_rejects_mixed_checkpoints_with_same_execution_sha(tmp_path):
    plan = runner_plan(rollout_count_per_task=2, enabled_metric_ids=())
    units = FilesystemRolloutUnitStore(tmp_path, plan, execution_sha256="c" * 64)
    for index, unit in enumerate(plan_rollout_units(plan, block_size=1)):
        runner = _runner(plan)
        runner.policy.runtime_metadata = lambda: {"checkpoint_identity": {"revision": f"checkpoint-{index}"}}
        runner.run_unit(unit, unit_store=units)
    with pytest.raises(ArtifactError, match="different runtime identities"):
        _runner(plan).run_from_units(units, block_size=1)


def test_assembly_pins_each_worker_manifest_before_consuming_traces(tmp_path, monkeypatch):
    from ovlab_core.artifact_identity import atomic_json
    from ovlab_runner.canonical_readers import read_json

    plan = runner_plan(rollout_count_per_task=2, enabled_metric_ids=())
    units = FilesystemRolloutUnitStore(tmp_path / "units", plan, execution_sha256="c" * 64)
    first, last = plan_rollout_units(plan, block_size=1)
    for unit in (first, last):
        _runner(plan).run_unit(unit, unit_store=units)

    assembler = _runner(plan)
    assembler.store = FilesystemRunArtifactStore(tmp_path / "canonical")
    evaluate = assembler._evaluate

    def change_next_worker(trace):
        path = units.root / last.unit_id / "unit.json"
        # A newly sealed document can verify on its own but differ from the
        # exact worker evidence already recorded in manifest.started.json.
        atomic_json(path, dict(read_json(path), runtime={"worker": "new"}), exclusive=False)
        assert units.verify(last)
        return evaluate(trace)

    monkeypatch.setattr(assembler, "_evaluate", change_next_worker)
    with pytest.raises(ArtifactError, match="manifest changed during assembly"):
        assembler.run_from_units(units, block_size=1)
    assert list(assembler.store.root.iterdir()) == []


def test_unit_requires_typed_identity_and_worker_evidence(tmp_path):
    from ovlab_core.artifact_identity import atomic_json
    from ovlab_runner.canonical_readers import read_json

    plan = runner_plan(enabled_metric_ids=())
    units = FilesystemRolloutUnitStore(tmp_path, plan, execution_sha256="c" * 64)
    unit, = plan_rollout_units(plan, block_size=1)
    traces = _runner(plan).run_unit(unit)
    for runtime in (None, {"elapsed": float("nan")}):
        with pytest.raises(ArtifactError):
            units.publish(unit, traces, runtime=runtime, runtime_identity={})
        assert not units.verify(unit)
    units.publish(unit, traces, runtime={}, runtime_identity={})
    path = tmp_path / unit.unit_id / "unit.json"
    document = read_json(path)
    atomic_json(path, dict(document, runtime=None), exclusive=False)
    with pytest.raises(ArtifactError, match="runtime evidence"):
        units.evidence(unit)
    atomic_json(path, dict(document, unit=dict(document["unit"], start_index=False)), exclusive=False)
    with pytest.raises(ArtifactError, match="identity differs"):
        units.read(unit)
