"""Public report evidence preserves recorded bytes and verifies each newly opened run."""
import hashlib
import json

import numpy as np
import pytest

from ovlab_runner.canonical_readers import file_inventory, open_evaluation_run, open_training_run
from ovlab_runner.evidence import ArtifactError, EvaluationEvidence, TrainingEvidence


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def seal(root):
    write(root / "integrity.json", {
        "schema_version": "ovlab-integrity/1.0.0", "algorithm": "sha256",
        "files": file_inventory(root, exclude=("integrity.json",)),
    })


def evaluation(root):
    write(root / "manifest.started.json", {"run_id": "archived"})
    write(root / "plan.json", {"rollout_count_per_task": 1})
    task = root / "tasks/key"
    write(task / "metrics.task.json", [{"scope": "task", "value": 0}])
    episode = task / "episodes/key-0"
    write(episode / "trace.finalized.json", {})
    write(episode / "metrics.episode.json", [{"scope": "episode", "value": 1}])
    array = episode / "applied.npy"
    np.save(array, np.array([4.5]), allow_pickle=False)
    write(episode / "trace.json", {"action": {
        "$array": array.name, "shape": [1], "dtype": "float64",
        "sha256": hashlib.sha256(array.read_bytes()).hexdigest(),
    }})
    return episode


def test_archived_evaluation_metrics_and_bounded_episode_access(tmp_path):
    episode = evaluation(tmp_path)
    write(tmp_path / "manifest.completed.json", {"status": "completed"})
    seal(tmp_path)
    (tmp_path / "unfinished.tmp").write_bytes(b"unfinished")
    run = EvaluationEvidence(tmp_path)
    assert run.provenance["verification"] == "verified"
    assert run.renderer["acceleration"] == "unknown"
    assert run.connection == {}
    task, = run.tasks
    item, = task.episodes
    assert run.episode(item.reference) is item
    assert item.video() is None
    assert list(open_evaluation_run(tmp_path).metric_results) == item.metrics() + task.metrics
    reference = item.trace_document()["action"]
    assert item.array(reference).tolist() == [4.5]
    with pytest.raises(ArtifactError, match="unknown finalized"):
        run.episode("../outside")
    with pytest.raises(ArtifactError, match="relative"):
        item.array(dict(reference, **{"$array": "../other.npy"}))
    with pytest.raises(ArtifactError, match="shape"):
        item.array(dict(reference, shape=[2]))
    (episode / "applied.npy").write_bytes(b"changed")
    with pytest.raises(ArtifactError, match="checksum"):
        item.array(reference)
    for reader in (EvaluationEvidence, open_evaluation_run):
        with pytest.raises(ArtifactError, match="checksum"):
            reader(tmp_path, allow_partial=True)


def test_partial_is_explicit_and_never_advertised_as_verified(tmp_path):
    episode = evaluation(tmp_path)
    (episode / "trace.finalized.json").unlink()
    with pytest.raises(ArtifactError, match="finalized"):
        EvaluationEvidence(tmp_path)
    run = EvaluationEvidence(tmp_path, allow_partial=True)
    assert run.tasks[0].episodes == ()
    assert run.integrity_sha256 is None
    assert run.provenance["verification"] == "partial-input"


def test_invalid_recorded_metrics_are_rejected_by_both_evaluation_readers(tmp_path):
    evaluation(tmp_path)
    write(tmp_path / "manifest.failed.json", {"status": "interrupted"})
    (tmp_path / "tasks/key/metrics.task.json").write_text('[{"value":0,"value":1}]')
    seal(tmp_path)
    for reader in (EvaluationEvidence, open_evaluation_run):
        with pytest.raises(ArtifactError, match="recorded metric results"):
            reader(tmp_path)


@pytest.mark.parametrize("metrics", [b'{"step":1}\r\n\r\n{"step":2}\n', b'{"step":1,"step":2}'])
def test_training_stream_matches_verification_and_preserves_original_bytes(tmp_path, metrics):
    write(tmp_path / "training-plan.json", {"scientific": {}})
    write(tmp_path / "result.json", {"status": "completed"})
    (tmp_path / "metrics.jsonl").write_bytes(metrics)
    write(tmp_path / "manifest.json", {"schema_version": "ovlab.training-run/v1",
                                       "status": "completed", "files": file_inventory(tmp_path)})
    if b',"step"' in metrics:
        for reader in (TrainingEvidence, open_training_run):
            with pytest.raises(ArtifactError, match="duplicate JSON key"):
                reader(tmp_path)
        return
    run = TrainingEvidence(tmp_path)
    assert run.data_flow is None and run.provenance["data_flow_sha256"] is None
    assert run.metrics == list(open_training_run(tmp_path).metric_results) == [{"step": 1}, {"step": 2}]
    assert run.metrics_bytes == metrics
    assert run.provenance["metrics_sha256"] == hashlib.sha256(metrics).hexdigest()
    (tmp_path / "metrics.jsonl").write_bytes(metrics + b"\n")
    for reader in (TrainingEvidence, open_training_run):
        with pytest.raises(ArtifactError, match="checksum"):
            reader(tmp_path)
