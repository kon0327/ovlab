from dataclasses import replace
import json
from pathlib import Path

import pytest

from helpers.contexts import make_run_context
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl import paired_comparison
from ovlab_benchctl.application import OvlabApplication
from ovlab_benchctl.cli import main
from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_benchctl.paired_comparison import compare_evaluation_runs
from ovlab_benchctl.rollout_evidence import read_rollout_evidence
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


def test_noninferiority_requires_a_capable_provider(tmp_path, monkeypatch):
    app = OvlabApplication(ROOT, environment={"OVLAB_RUNS_ROOT": str(tmp_path)})
    first, second = _run(tmp_path, "left"), _run(tmp_path, "right")
    load = paired_comparison.load_module

    def unsupported(*args, **kwargs):
        provider = load(*args, **kwargs)
        monkeypatch.setattr(provider, "supports_noninferiority", False)
        return provider

    monkeypatch.setattr(paired_comparison, "load_module", unsupported)
    with pytest.raises(ConfigCompatibilityError, match="does not support noninferiority"):
        compare_evaluation_runs(app, first.name, second.name, provider=PROVIDER,
                                settings={"noninferiority_margin": .05})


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


def test_followup_design_and_budget_are_opt_in(tmp_path, monkeypatch, capsys):
    reference = _run(tmp_path, "left")
    variant = _run(tmp_path, "right", winning_policy=True)
    monkeypatch.setenv("OVLAB_ROOT", str(ROOT))
    monkeypatch.setenv("OVLAB_RUNS_ROOT", str(tmp_path))
    command = ["eval", "compare", str(reference), str(variant), "--provider", PROVIDER,
               "--bootstrap-replicates", "100", "--json"]

    def compare(*extra):
        code = main(command + list(extra))
        captured = capsys.readouterr()
        assert code == 0, (captured.err, captured.out)
        return json.loads(captured.out)["result"]

    plain = compare()
    assert "sample_size" not in plain and "budget" not in plain and "noninferiority" not in plain
    tested = compare("--noninferiority-margin", "0.05")
    assert tested.pop("noninferiority")["margin"] == 0.05
    assert tested == plain
    planned = compare("--target-delta", "0.1")
    assert planned["sample_size"]["status"] == "estimated"
    budget = planned["budget"]
    assert budget["basis"] == "recommended"
    assert budget["pairs"] == planned["sample_size"]["recommended_pairs"]
    assert budget["status"] == "unavailable" and budget["estimated_gpu_hours"] is None
    for role in ("reference", "variant"):
        assert budget[role]["source_integrity_sha256"] == plain["source_integrity_sha256"][role]
        assert budget[role]["reason"] == "no_cuda_policy_evidence"
    assert {k: planned[k] for k in plain} == plain
    explicit = compare("--budget-pairs", "22")
    assert "sample_size" not in explicit
    assert explicit["budget"]["pairs"] == 22 and explicit["budget"]["basis"] == "explicit"


def test_identical_outcomes_need_more_pilot_data_but_can_price_a_fixed_grid(tmp_path):
    app = OvlabApplication(ROOT, environment={"OVLAB_RUNS_ROOT": str(tmp_path)})
    paths = [_run(tmp_path, name).name for name in ("left", "right")]
    settings = {"sample_size": {"target_delta": .05, "power": .9, "alpha": .01}}
    result = compare_evaluation_runs(app, *paths, provider=PROVIDER, settings=settings)
    assert result["sample_size"]["reason"] == "no_discordant_pairs"
    assert "budget" not in result
    fixed = compare_evaluation_runs(app, *paths, provider=PROVIDER, settings=settings, budget_pairs=17)
    assert fixed["sample_size"] == result["sample_size"]
    assert fixed["budget"]["pairs"] == 17


@pytest.mark.parametrize("extra", [
    ["--noninferiority-margin", "nan"], ["--noninferiority-margin", "0"], ["--noninferiority-margin", "1"],
    ["--power", ".9"], ["--alpha", ".01"], ["--budget-pairs", "0"],
    ["--target-delta", "nan"], ["--target-delta", "5"], ["--target-delta", ".05", "--power", ".5"],
    ["--target-delta", ".03", "--alpha", "inf"],
])
def test_bad_planning_options_are_usage_errors(extra, capsys):
    code = main(["eval", "compare", "left", "right", "--provider", PROVIDER, "--json", *extra])
    output = capsys.readouterr()
    assert code != 0 and "usage_error" in output.out + output.err


@pytest.mark.parametrize("field", ["task_id", "rollout_index", "episode_seed", "limit"])
def test_sealed_runs_cannot_change_worker_horizon_or_reset_inputs(tmp_path, field):
    app = OvlabApplication(ROOT, environment={"OVLAB_RUNS_ROOT": str(tmp_path)})
    first, second = _run(tmp_path, "left"), _run(tmp_path, "right")
    for trace in second.glob("tasks/*/episodes/*/trace.json"):
        document = json.loads(trace.read_text())
        if field == "limit":
            document["metadata"]["task_maximum_steps"] = 20
        else:
            document["metadata"]["benchmark_reset"][field] = "different" if field == "task_id" else -1
        trace.write_text(json.dumps(document))
    (second / "integrity.json").write_text(json.dumps(integrity_document(second)))
    with pytest.raises(ArtifactError, match="step limits" if field == "limit" else "benchmark reset"):
        compare_evaluation_runs(app, first.name, second.name, provider=PROVIDER)
