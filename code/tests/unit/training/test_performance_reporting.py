"""Training presentation preserves recorded telemetry through the report SDK."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from helpers.report_modules import ReportFixture, STANDARD_CONFIG, report_application
from ovlab_runner import ArtifactError
from ovlab_reports_standard.training_derived import build_training_performance_model


def _write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training_run(root, *, extra_metrics=None):
    run = root / "training-fixture"
    run.mkdir(parents=True)
    _write_json(run / "training-plan.json", {
        "scientific": {"profile": {"id": "lora-smoke"}},
    })
    _write_json(run / "result.json", {
        "schema_version": "ovlab.training-result/v1", "run_id": run.name,
        "status": "completed", "peak_vram_bytes": 5000,
        "peak_reserved_vram_bytes": 6000,
        "performance": {
            "parameter_counts": {
                "total": 1000, "trainable": 100, "frozen": 900,
                "adapter": 100, "trainable_adapter": 100,
            },
            "estimated_compute_method": "dense-parameter-token-proxy/training-v1",
        },
    })
    rows = [
        {
            "schema_version": "ovlab.training-metric/v1", "global_step": step,
            "training_loss": 1.0 / step, "step_duration_ms": 10.0 * step,
            "gpu_memory_allocated_bytes": 1024 * 1024 * step,
            "gpu_memory_reserved_bytes": 2 * 1024 * 1024 * step,
            "gpu_memory_peak_bytes": 3 * 1024 * 1024 * step,
            "gpu_memory_peak_reserved_bytes": 4 * 1024 * 1024 * step,
            "estimated_gflops": 5.0 * step,
            "performance": {"estimated_compute": {
                "method": "dense-parameter-token-proxy/training-v1",
                "formula": "(2 * runtime_parameters + 4 * trainable_parameters) * non_padding_tokens * forward_backward_passes",
                "qualification": "analytical proxy; not hardware FLOP measurement",
            }},
        }
        for step in (1, 2)
    ]
    if extra_metrics is not None:
        for row, extra in zip(rows, extra_metrics, strict=True):
            row.update(extra)
    (run / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    files = []
    for path in sorted(run.iterdir()):
        files.append({"path": path.name, "size": path.stat().st_size, "sha256": _sha(path)})
    _write_json(run / "manifest.json", {
        "schema_version": "ovlab.training-run/v1", "run_id": run.name,
        "status": "completed", "scientific_training_id": "training-abc",
        "execution_plan_id": "execution-def", "checkpoint_id": "checkpoint-123",
        "files": files,
    })
    return run


def test_training_performance_report_tracks_vram_compute_and_parameter_classes(tmp_path):
    run = _training_run(tmp_path / "training-runs")
    model = build_training_performance_model(run)
    assert model["parameter_counts"]["adapter"] == 100
    assert model["system_metrics"]["peak_allocated_bytes"] == 5000
    assert model["system_metrics"]["estimated_total_gflops"] == 15.0
    assert model["system_metrics"]["compute_estimator"]["method"].endswith("training-v1")
    assert model["system_metrics"]["statistics"]["allocated_mib"]["maximum"] == 2.0
    assert model["system_metrics"]["statistics"]["gradient_clipping"] is None

    engine = ReportFixture(run.parent, tmp_path / "derived", category="train")
    generated = engine.generate(run.name)
    target = Path(generated["output"])
    assert generated["integrity"] == "verified"
    assert json.loads((target / "model.json").read_text())["charts"]["vram_tracking"]
    assert json.loads((target / "model.json").read_text())["charts"]["estimated_compute"]
    html = (target / "index.html").read_text(encoding="utf-8")
    assert "Complete report evidence" in html
    assert engine.verify(run.name)["canonical_run_modified"] is False
    interactive = Path(generated["output"])
    assert interactive.parent == tmp_path / "derived/html/training-fixture"
    dashboard = json.loads((interactive / "report.json").read_text())
    assert dashboard["evidence"] is None
    assert dashboard["counts"]["examples_seen"] is None
    assert dashboard["counts"]["dataset_records"] is None
    assert generated["integrity"] == "verified"
    assert engine.generate(run.name)["reused"] is True
    (interactive / "index.html").write_text("tamper")
    with pytest.raises(ArtifactError, match="checksum mismatch"):
        engine.verify(run.name)


def test_gradient_clipping_report_counts_recorded_decisions_per_group(tmp_path):
    run = _training_run(tmp_path / "training-runs", extra_metrics=[
        {"gradient_group_norms": {"adapter": 0.25, "head": 5.0}, "gradient_clipped_groups": ["adapter", "head"]},
        {"gradient_group_norms": {"adapter": 0.5, "head": 3.0, "other": 0.1}, "gradient_clipped_groups": ["head"]},
    ])
    before = (run / "metrics.jsonl").read_bytes()
    generated = ReportFixture(run.parent, tmp_path / "derived", category="train").generate(run.name)
    target = Path(generated["output"])
    model = json.loads((target / "model.json").read_text())
    stats = model["system_metrics"]["statistics"]["gradient_clipping"]
    assert stats["recorded_steps"] == stats["clipped_steps"] == 2
    assert stats["clipped_fraction"] == 1
    groups = stats["groups"]
    assert groups["adapter"]["clipped_fraction"] == 0.5
    assert groups["adapter"]["gradient_norm"]["mean"] == 0.375
    assert groups["head"]["clipped_fraction"] == 1
    assert groups["other"]["recorded_steps"] == 1
    assert groups["other"]["clipped_fraction"] == 0
    dashboard = json.loads((target / "report.json").read_text())
    assert dashboard["performance"]["statistics"]["gradient_clipping"] == stats
    assert "Gradient clipping affected 1 of 2 recorded steps (50.00%) for adapter." in dashboard["notes"]
    assert (run / "metrics.jsonl").read_bytes() == before


@pytest.mark.parametrize("missing", [{}, {"gradient_clipped_groups": ["unknown"]},
                                     {"gradient_clipped_groups": ["master", "master"]}])
def test_gradient_clipping_does_not_count_incomplete_or_invalid_decisions(tmp_path, missing):
    run = _training_run(tmp_path / "training-runs", extra_metrics=[
        {"gradient_group_norms": {"master": 8.0}, **missing},
        {"gradient_group_norms": {"master": 0.1}, "gradient_clipped_groups": []},
    ])
    stats = build_training_performance_model(run)["system_metrics"]["statistics"]["gradient_clipping"]
    assert stats["recorded_steps"] == 1
    assert stats["groups"]["master"]["recorded_steps"] == 1
    assert stats["groups"]["master"]["clipped_fraction"] == 0


def test_unified_training_report_exposes_complete_evidence_without_derived_tree(tmp_path):
    run = _training_run(tmp_path / "runs" / "exp-one" / "train" / "model-a" / "ablation-1")
    root = tmp_path / "exports" / "exp-one" / "train" / "model-a" / "ablation-1" / "interactive"
    engine = ReportFixture(run.parent, root, category="train")
    before = (run / "manifest.json").read_bytes()
    generated = engine.generate(run.name)
    target = Path(generated["output"])
    model = json.loads((target / "model.json").read_text())
    assert model["system_metrics"]["estimated_total_gflops"] == 15.0
    assert model["charts"]["vram_tracking"]
    assert model["source"]["training_manifest_sha256"] == _sha(run / "manifest.json")
    assert "Complete report evidence" in (target / "index.html").read_text()
    assert not list((tmp_path / "exports").rglob("derived"))
    assert engine.verify(run.name)["integrity"] == "verified"
    assert engine.generate(run.name)["reused"] is True
    assert before == (run / "manifest.json").read_bytes()


def test_interactive_training_uses_actual_counts_and_forward_pass_evidence(tmp_path):
    from ovlab_openvla_training.training_evidence import action_token_counts, capture_data_flow
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")

    batch = {"input_ids": torch.tensor([[1, 10, 11, 2]]), "attention_mask": torch.ones((1, 4), dtype=torch.long),
        "labels": torch.tensor([[-100, 10, 11, 2]]), "pixel_values": torch.zeros((1, 6, 64, 64))}
    # Two vision tokens, then aligned text logits. EOS is excluded from action accuracy.
    logits = torch.zeros((1, 6, 16))
    logits[0, 2, 10] = 1
    logits[0, 3, 12] = 1
    logits[0, 4, 2] = 1
    output = SimpleNamespace(logits=logits, loss=torch.tensor(.75))
    assert action_token_counts(output, batch["labels"], 9) == (1, 2)
    tokenizer = SimpleNamespace(decode=lambda ids: "decoded " + str(ids))
    evidence = capture_data_flow(batch, output, tokenizer, dataset_records=123,
        pixel_dtype=torch.bfloat16, optimizer=SimpleNamespace(defaults={"lr": .001, "betas": (.9, .999)}))
    assert evidence["input_batch"]["pixel_values"]["shape"] == [1, 6, 64, 64]
    assert evidence["input_batch"]["pixel_values"]["dtype"] == "torch.bfloat16"
    assert evidence["input_record"]["pixel_values"]["dtype"] == "torch.bfloat16"
    assert evidence["input_record"]["pixel_values"]["truncated"] is True
    assert evidence["output_record"]["predicted_tokens"]["values"] == [10, 12, 2]
    assert evidence["output_batch"]["logits"]["shape"] == [1, 6, 16]
    run = _training_run(tmp_path / "training-runs")
    _write_json(run / "data-flow.json", evidence)
    plan = json.loads((run / "training-plan.json").read_text())
    plan["scientific"]["training"] = {"per_device_batch_size": 1, "gradient_accumulation_steps": 2, "learning_rate": .001}
    _write_json(run / "training-plan.json", plan)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        row.update(examples_seen=2, microbatches=2, action_token_count=4, action_token_correct=2, action_token_accuracy=.5)
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["files"] = [{"path": path.name, "size": path.stat().st_size, "sha256": _sha(path)}
        for path in sorted(run.iterdir()) if path.name != "manifest.json"]
    _write_json(run / "manifest.json", manifest)
    before = {path.name: _sha(path) for path in run.iterdir()}
    generated = ReportFixture(run.parent, tmp_path / "derived", category="train").generate(run.name)
    dashboard = json.loads((Path(generated["output"]) / "report.json").read_text())
    parameters = {item["label"]: item for group in dashboard["key_parameters"] for item in group["items"]}
    assert parameters["Learning rate"] == {
        "label": "Learning rate", "value": .001,
        "source": "run/training-plan.json:scientific.training.learning_rate",
    }
    assert parameters["Batch size per device"]["value"] == 1
    assert parameters["Gradient accumulation steps"]["value"] == 2
    assert parameters["Training objective"]["value"] is None
    derived_html = (Path(generated["output"]) / "index.html").read_text()
    assert "Complete report evidence" in derived_html
    assert dashboard["counts"] == {"optimizer_steps": 2, "dataset_records": 123, "examples_seen": 4,
        "microbatches": 4, "supervised_action_tokens": 8}
    assert dashboard["hyperparameters"]["optimizer"]["betas"] == [.9, .999]
    assert dashboard["evidence"]["output_record"]["targets"]["values"] == [10, 11, 2]
    assert {path.name: _sha(path) for path in run.iterdir()} == before


def test_training_report_rejects_unfinalized_batch_evidence(tmp_path):
    run = _training_run(tmp_path / "training-runs")
    _write_json(run / "data-flow.json", {"dataset_records": 999})
    with pytest.raises(ArtifactError, match="absent from the finalized inventory"):
        ReportFixture(run.parent, tmp_path / "derived", category="train").generate(run.name)


def test_training_parameters_selected_by_report_config_change_only_derived_output(tmp_path):
    from ovlab_reports_standard.key_parameters import default_key_parameters

    run = _training_run(tmp_path / "runs/train")
    before = {path.name: _sha(path) for path in run.iterdir()}
    default = ReportFixture(run.parent, tmp_path / "reports", category="train").generate(run.name)
    parameters = default_key_parameters("train")
    group = next(group for group in parameters["groups"] if group["stage"] == "policy")
    group["items"] = [next(item for item in group["items"] if item["label"] == "Trainable parameters")]
    group["items"][0]["label"] = "Selected weights"
    parameters["groups"] = [group]
    selected = ReportFixture(run.parent, tmp_path / "reports", category="train",
                             settings={"training_key_parameters": parameters})
    generated = selected.generate(run.name)
    assert generated["build_id"] != default["build_id"]
    model = json.loads((Path(generated["output"]) / "model.json").read_text())
    assert model["key_parameters"][0]["items"] == [{"label": "Selected weights", "value": 100,
        "source": "run/result.json:performance.parameter_counts.trainable"}]
    assert selected.verify(run.name)["integrity"] == "verified"
    assert {path.name: _sha(path) for path in run.iterdir()} == before


def test_training_new_build_does_not_change_previous_build_permissions(tmp_path):
    run = _training_run(tmp_path / "runs/train")
    reports = ReportFixture(run.parent, tmp_path / "reports", category="train")
    first = reports.generate(run.name)
    old = Path(first["output"])
    old.chmod(0o550)
    try:
        from ovlab_reports_standard.key_parameters import default_key_parameters
        parameters = default_key_parameters("train")
        parameters["groups"] = parameters["groups"][:1]
        reports.settings["training_key_parameters"] = parameters
        assert reports.generate(run.name)["build_id"] != first["build_id"]
        assert old.stat().st_mode & 0o7777 == 0o550
        assert reports.verify(run.name, build_id=first["build_id"])["integrity"] == "verified"
    finally:
        old.chmod(0o2770)


def test_training_performance_report_cli_uses_read_only_source_contract(tmp_path):
    model_data = tmp_path / "model-data"
    run = _training_run(model_data / "training-runs")
    repository = Path(__file__).resolve().parents[4]
    completed = subprocess.run(
        [str(repository / "ovlab"), "train", "report", "--run", run.name, "--json"],
        cwd=repository,
        env={
            **os.environ, "OVLAB_PYTHON": sys.executable,
            "OVLAB_REPORTING_RUNTIME": "host", "OVLAB_REPORT_CONFIG": STANDARD_CONFIG,
            "OVLAB_MODEL_DATA_ROOT": str(model_data),
            "OVLAB_EXPORTS_ROOT": str(tmp_path / "exports"),
        },
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert completed.returncode == 0 and completed.stderr == ""
    result = json.loads(completed.stdout)["result"]
    assert result["source_run_ids"] == [run.name]
    assert result["canonical_run_modified"] is False
