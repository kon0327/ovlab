from dataclasses import replace
import json
from pathlib import Path

import pytest

from helpers.contexts import make_run_context
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.application import OvlabApplication
from ovlab_benchctl.cli import main
from ovlab_benchctl.paired_comparison import compare_evaluation_runs, read_rollout_evidence
from ovlab_benchctl.run_references import run_hash
from ovlab_benchctl.strict_yaml import dumps
from ovlab_runner import ArtifactError, DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore, RunConfigurationSnapshot
from ovlab_runner.artifacts.layout import run_key
from ovlab_runner.reporting import integrity_document


ROOT = Path(__file__).resolve().parents[3]
PROVIDER = "module:metric:metrics-standard/task-success"


def _run(runs, run_id, *, winning_policy=False, state="state", benchmark_config="same"):
    class Benchmark(TrackingBenchmark):
        def _reset_episode(self, context):
            result = super()._reset_episode(context)
            return replace(result, metadata={"initial_state_id": f"{state}-{context.seed}"} if state else {})

        def _step(self, request):
            self._terminal_outcome = "success" if request.requested_action[0] > 0 else "failure"
            return super()._step(request)

    class Policy(TrackingPolicy):
        def _predict(self, observation):
            prediction = super()._predict(observation)
            return replace(prediction, actions=prediction.actions * 0 + (0.25 if winning_policy else 0))

    plan = runner_plan(run_context=make_run_context(run_id=run_id), rollout_count_per_task=2,
                       enabled_metric_ids=(), metadata={
        "benchmark_identity": {"plugin_id": "test-benchmark", "benchmark_id": "test",
                               "version": "1", "source_revision": "a" * 40},
        "benchmark_task_set": {"catalog_id": "test-catalog", "catalog_sha256": "b" * 64},
    })
    configuration = dumps({
        "scientific_config_hash": "c" * 64, "execution_config_hash": "d" * 64,
        "scientific_config": {"components": {"benchmark": {"settings": {"fixture": benchmark_config}}},
                              "benchmark_plugin": {"catalog_sha256": "b" * 64}},
    })
    runner = ExperimentRunner(plan, Benchmark(maximum_steps=1), Policy(), FilesystemRunArtifactStore(runs),
                              clock=DeterministicClock(), configuration_snapshot=RunConfigurationSnapshot(
                                  "kind: test\n", configuration, "c" * 64, "d" * 64))
    runner.connect()
    runner.run()
    return runs / run_key(run_id)


def test_paired_cli_uses_explicit_module_and_sealed_rollouts(tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    reference = _run(runs, "reference")
    variant = _run(runs, "variant", winning_policy=True)
    monkeypatch.setenv("OVLAB_ROOT", str(ROOT))
    monkeypatch.setenv("OVLAB_RUNS_ROOT", str(runs))
    code = main(["eval", "compare", run_hash(reference.name), str(variant), "--provider", PROVIDER,
                 "--bootstrap-replicates", "100", "--json"])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    result = json.loads(captured.out)["result"]
    assert result["reference_run_id"] == "reference"
    assert result["variant_run_id"] == "variant"
    assert result["provider"] == PROVIDER
    assert PROVIDER in result["metric_source_lock"]["providers"]
    assert result["pair_count"] == 2
    assert result["variant_only"] == 2
    assert result["delta_success_rate"] == 1
    assert result["source_integrity_sha256"]["reference"] == read_rollout_evidence(reference).integrity_sha256


def test_paired_comparison_rejects_missing_reset_identity_and_changed_plan(tmp_path):
    app = OvlabApplication(ROOT, environment={"OVLAB_RUNS_ROOT": str(tmp_path)})
    first = _run(tmp_path, "reference")
    for label, inputs, error in (
        ("no-reset", {"state": ""}, "lacks initial_state_id"),
        ("different-state", {"state": "other"}, "different reset evidence"),
        ("different-benchmark", {"benchmark_config": "other"}, "identical benchmark plans"),
    ):
        other = _run(tmp_path, label, **inputs)
        with pytest.raises(ArtifactError, match=error):
            compare_evaluation_runs(app, first.name, other.name, provider=PROVIDER)


def test_paired_comparison_rejects_changed_canonical_bytes(tmp_path):
    first = _run(tmp_path, "reference")
    trace = next(first.glob("tasks/*/episodes/*/trace.json"))
    trace.write_text("{}")
    with pytest.raises(ArtifactError, match="checksum|size"):
        read_rollout_evidence(first)


def test_paired_comparison_verifies_planned_seed_even_for_sealed_data(tmp_path):
    first = _run(tmp_path, "reference")
    trace = next(first.glob("tasks/*/episodes/*/trace.json"))
    document = json.loads(trace.read_text())
    document["episode_context"]["seed"] += 1
    trace.write_text(json.dumps(document))
    (first / "integrity.json").write_text(json.dumps(integrity_document(first)))
    with pytest.raises(ArtifactError, match="episode seed differs from the planned seed"):
        read_rollout_evidence(first)
