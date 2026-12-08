"""Atomic, checked storage for completed rollout units outside canonical runs."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ovlab_core.artifact_identity import SHA256_RE, atomic_json
from ovlab_core.contracts import EpisodeTerminalStatus, EpisodeTrace

from ..canonical_readers import file_inventory, plain, read_json, sha256, verify_inventory
from ..errors import ArtifactError
from ..execution import episode_identifiers
from .codec import TraceCodec


_MANIFEST = "unit.json"
_TERMINAL_OUTCOMES = {EpisodeTerminalStatus.SUCCESS, EpisodeTerminalStatus.FAILURE, EpisodeTerminalStatus.TIME_LIMIT}


class FilesystemRolloutUnitStore:
    """Use a separate staging root and the same immutable plan for every worker."""

    def __init__(self, root, plan, *, execution_sha256: str):
        if not isinstance(execution_sha256, str) or not SHA256_RE.fullmatch(execution_sha256):
            raise ArtifactError("rollout units require a verified execution SHA-256 identity")
        self.root = Path(root)
        self.plan = plan
        self.execution_sha256 = execution_sha256
        self.codec = TraceCodec()

    def _path(self, unit):
        unit.validate(self.plan)
        return self.root / unit.unit_id

    def _verified_path(self, unit) -> Path | None:
        path = self._path(unit)
        if path.is_symlink():
            raise ArtifactError("rollout unit must not be a symlink")
        if not path.exists():
            return None
        manifest = read_json(path / _MANIFEST)
        if manifest.get("unit") != unit.canonical():
            raise ArtifactError("stored rollout unit identity differs from the requested unit")
        if manifest.get("execution_sha256") != self.execution_sha256:
            raise ArtifactError("stored rollout unit belongs to another execution identity")
        verify_inventory(path, manifest.get("files"), exact=True, exclude=(_MANIFEST,))
        return path

    def verify(self, unit) -> bool:
        """Verify publication and checksums, returning false for missing units."""
        return self._verified_path(unit) is not None

    def evidence(self, unit) -> dict | None:
        path = self._verified_path(unit)
        if path is None:
            return None
        manifest = path / _MANIFEST
        document = read_json(manifest)
        return {"unit_id": unit.unit_id, "manifest_sha256": sha256(manifest),
                "task_id": str(unit.task_id), "start_index": unit.start_index, "stop_index": unit.stop_index,
                "runtime": document["runtime"], "runtime_identity": document["runtime_identity"]}

    def read(self, unit) -> tuple[EpisodeTrace, ...] | None:
        path = self._verified_path(unit)
        if path is None:
            return None
        try:
            traces = tuple(self.codec.decode(path / str(index))
                           for index in range(unit.start_index, unit.stop_index))
        except Exception as exc:
            raise ArtifactError("cannot decode stored rollout unit traces") from exc
        self._validate_traces(unit, traces)
        return traces

    def publish(self, unit, traces, *, runtime, runtime_identity) -> tuple[EpisodeTrace, ...]:
        path = self._path(unit)
        traces = tuple(traces)
        self._validate_traces(unit, traces)
        existing = self.read(unit)
        if existing is not None:
            return existing
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{unit.unit_id}.", dir=self.root) as temporary:
            staging = Path(temporary) / "unit"
            for trace in traces:
                self.codec.encode(trace, staging / str(trace.episode_context.rollout_index))
            files = file_inventory(staging)
            for record in files:
                with (staging / record["path"]).open("rb") as stream:
                    os.fsync(stream.fileno())
            for directory in sorted((path for path in staging.rglob("*") if path.is_dir()), reverse=True):
                _sync_directory(directory)
            atomic_json(staging / _MANIFEST, {
                "unit": unit.canonical(), "execution_sha256": self.execution_sha256, "files": files,
                "runtime": plain(runtime), "runtime_identity": plain(runtime_identity),
            })
            try:
                staging.rename(path)
            except OSError:
                winner = self.read(unit)
                if winner is None:
                    raise
                return winner
            _sync_directory(self.root)
        return traces

    def _validate_traces(self, unit, traces):
        if len(traces) != unit.stop_index - unit.start_index:
            raise ArtifactError("rollout unit is missing one or more traces")
        for index, trace in enumerate(traces, unit.start_index):
            if (not isinstance(trace, EpisodeTrace) or trace.terminal_status not in _TERMINAL_OUTCOMES
                    or trace.end_timestamp_ns is None):
                raise ArtifactError("rollout unit requires completed episode traces")
            episode = trace.episode_context
            episode_id, instruction_id = episode_identifiers(self.plan, unit.task_id, unit.task_order_index, index)
            if (episode.run_id != self.plan.run_context.run_id or episode.task_id != unit.task_id
                    or episode.rollout_index != index or trace.metadata.get("plan_hash") != unit.plan_hash
                    or episode.seed != self.plan.episode_seed(unit.task_id, unit.task_order_index, index)
                    or episode.episode_id != episode_id or episode.initial_instruction.instruction_id != instruction_id):
                raise ArtifactError("episode identity differs from its rollout unit")


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
