"""Public, read-only canonical evidence for independent report providers.

Open once per rendering operation on read-only storage. Each new open validates
the complete inventory. Only explicitly requested unfinished evaluations can
lack a final seal. Trace arrays are loaded on demand, one episode at a time.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

from . import canonical_readers as _read
from .artifacts.layout import safe_key as artifact_key
from .errors import ArtifactError
from .historical_metadata import renderer_report as _renderer_report

__all__ = ["ArtifactError", "EvaluationEvidence", "TrainingEvidence", "artifact_key"]


def _metrics(directory: Path, name: str) -> list[dict]:
    if not (directory / name).is_file():
        return []
    return _read._read_metric_results(_read.bounded_file(directory, name))


@dataclass(frozen=True)
class _Episode:
    root: Path
    reference: str

    def _file(self, relative: str) -> Path:
        return _read.bounded_file(self.root, self.reference + "/" + _read.relative_path(relative))

    @property
    def trace_reference(self) -> str:
        return Path(self.reference).name + "/trace.json"

    def decode(self):
        from .artifacts.codec import TraceCodec
        return TraceCodec().decode(self._file("trace.json").parent)

    def trace_document(self) -> dict:
        return _read.read_json(self._file("trace.json"))

    def array(self, reference):
        """Decode exactly the bytes whose checksum matches the recorded array reference."""
        import numpy as np
        data = self._file(reference["$array"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise ArtifactError("canonical array checksum mismatch")
        value = np.load(BytesIO(data), allow_pickle=False)
        if list(value.shape) != reference["shape"] or str(value.dtype) != reference["dtype"]:
            raise ArtifactError("canonical array shape or dtype mismatch")
        return value

    def metrics(self) -> list[dict]:
        return _metrics(self.root / self.reference, "metrics.episode.json")

    def video(self) -> dict | None:
        if (self.root / self.reference / "video.json").is_file():
            return _read.read_json(self._file("video.json"))
        return None

    def video_file(self) -> Path:
        video = self.video() or {}
        if video.get("status") != "available" or not video.get("path"):
            raise ArtifactError("canonical video is unavailable")
        return self._file(video["path"])


@dataclass(frozen=True)
class _Task:
    key: str
    metrics: list[dict]
    episodes: tuple[_Episode, ...]


class EvaluationEvidence:
    """Verified evaluation documents and finalized episodes in canonical task order."""

    def __init__(self, path: str | Path, *, allow_partial: bool = False):
        root = Path(path).expanduser().resolve()
        self.manifest = _read.verify_evaluation_run(root, allow_partial=allow_partial)
        self.started = _read.read_json(root / "manifest.started.json")
        self.plan = _read.read_json(root / "plan.json")
        self.connection = _read.read_json(root / "connection.json") if (root / "connection.json").is_file() else {}
        final = next((name for name in ("manifest.completed.json", "manifest.failed.json")
                      if (root / name).is_file()), None)
        self.final = _read.read_json(root / final) if final else {}
        self.renderer = _renderer_report(self.started, self.final)
        self.integrity_sha256 = _read.sha256(root / "integrity.json") if final else None
        configs = ["source_config.yaml", "resolved_config.yaml"]
        self.configuration = [{"path": name, "sha256": _read.sha256(root / name)}
                              for name in configs if (root / name).is_file()]
        self.provenance = {
            "started_manifest": "manifest.started.json", "final_manifest": final,
            "connection": "connection.json", "plan": "plan.json", "configuration": configs,
            "canonical_integrity": "integrity.json" if self.integrity_sha256 else None,
            "verification": "verified" if final else "partial-input",
        }
        tasks = []
        self._episodes = {}
        first_metadata = None
        for task in sorted((root / "tasks").glob("*")):
            if not task.is_dir():
                continue
            episodes = []
            for directory in sorted((task / "episodes").glob("*")):
                if first_metadata is None and (directory / "metadata.json").is_file():
                    first_metadata = directory / "metadata.json"
                if not (directory / "trace.finalized.json").is_file():
                    continue
                episode = _Episode(root, directory.relative_to(root).as_posix())
                episodes.append(episode)
                self._episodes[episode.reference] = episode
            tasks.append(_Task(task.name, _metrics(task, "metrics.task.json"), tuple(episodes)))
        self.first_episode_metadata = _read.read_json(first_metadata) if first_metadata else {}
        self.tasks = tuple(tasks)

    def episode(self, reference: str) -> _Episode:
        try:
            return self._episodes[reference]
        except KeyError as exc:
            raise ArtifactError(f"unknown finalized canonical episode: {reference}") from exc


class TrainingEvidence:
    """Verified finalized training inputs, including the original metric stream."""

    def __init__(self, path: str | Path):
        root = Path(path).expanduser().resolve()
        self.manifest = _read.verify_training_run(root)
        self.run_id = self.manifest.get("run_id", root.name)
        self.result = _read.read_json(root / "result.json")
        self.plan = _read.read_json(root / "training-plan.json")
        self.data_flow = _read.read_json(root / "data-flow.json") if (root / "data-flow.json").is_file() else None
        self.metrics, self.metrics_bytes = _read._read_metric_stream(root / "metrics.jsonl")
        hashes = {row["path"]: row["sha256"] for row in self.manifest["files"]}
        if hashlib.sha256(self.metrics_bytes).hexdigest() != hashes["metrics.jsonl"]:
            raise ArtifactError("training metric stream changed while reading")
        self.provenance = {
            "training_manifest_sha256": _read.sha256(root / "manifest.json"),
            "metrics_sha256": hashes["metrics.jsonl"], "result_sha256": hashes["result.json"],
            "plan_sha256": hashes["training-plan.json"], "data_flow_sha256": hashes.get("data-flow.json"),
        }
