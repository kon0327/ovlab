"""Atomic, checked storage for completed rollout units outside canonical runs."""

from contextlib import nullcontext
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from ovlab_core.artifact_identity import SHA256_RE, atomic_json
from ovlab_core.contracts import EpisodeTerminalStatus, EpisodeTrace

from ..canonical_readers import canonical_bytes, file_inventory, plain, read_json_with_sha256, verify_inventory
from ..errors import ArtifactError
from ..execution import episode_identifiers
from .codec import TraceCodec


_MANIFEST = "unit.json"
_ARCHIVE = "traces.zip"
_TERMINAL_OUTCOMES = {EpisodeTerminalStatus.SUCCESS, EpisodeTerminalStatus.FAILURE, EpisodeTerminalStatus.TIME_LIMIT}


def _validate_runtime(runtime, identity):
    if not isinstance(runtime, dict) or not isinstance(identity, dict):
        raise ArtifactError("rollout unit lacks worker runtime evidence")
    canonical_bytes((runtime, identity))


class FilesystemRolloutUnitStore:
    """Use a separate staging root and the same immutable plan for every worker."""

    def __init__(self, root, plan, *, execution_sha256: str, storage="files"):
        if storage not in ("files", "packed"):
            raise ArtifactError("rollout storage must be files or packed")
        self.storage = storage
        if not isinstance(execution_sha256, str) or not SHA256_RE.fullmatch(execution_sha256):
            raise ArtifactError("rollout units require a verified execution SHA-256 identity")
        self.root = Path(root)
        self.plan = plan
        self.execution_sha256 = execution_sha256
        self.codec = TraceCodec()

    def _path(self, unit):
        unit.validate(self.plan)
        return self.root / unit.unit_id

    def _verified_unit(self, unit, expected_manifest_sha256=None) -> tuple[Path, dict, str] | None:
        path = self._path(unit)
        if path.is_symlink():
            raise ArtifactError("rollout unit must not be a symlink")
        if not path.exists():
            return None
        manifest, checksum = read_json_with_sha256(path / _MANIFEST)
        if expected_manifest_sha256 is not None and checksum != expected_manifest_sha256:
            raise ArtifactError("rollout unit manifest changed during assembly")
        if canonical_bytes(manifest.get("unit")) != canonical_bytes(unit.canonical()):
            raise ArtifactError("stored rollout unit identity differs from the requested unit")
        if manifest.get("execution_sha256") != self.execution_sha256:
            raise ArtifactError("stored rollout unit belongs to another execution identity")
        _validate_runtime(manifest.get("runtime"), manifest.get("runtime_identity"))
        verify_inventory(path, manifest.get("files"), exact=True, exclude=(_MANIFEST,))
        storage = manifest.get("storage", "files")
        packed = storage == "packed"
        if (storage not in ("files", "packed") or packed != (path / _ARCHIVE).is_file()
                or (packed and len(manifest["files"]) != 1)):
            raise ArtifactError("rollout unit storage differs from its manifest")
        return path, manifest, checksum

    def pending_for_dispatch(self, units) -> list[int]:
        """Decide whether to start workers. Assembly always verifies the full set."""
        units = tuple(units)
        # A complete directory listing only selects the offline path. The runner
        # checks each manifest, inventory and execution identity before use.
        # Missing or damaged files during assembly must abort that invocation.
        try:
            published = {entry.name for entry in self.root.iterdir()}
        except FileNotFoundError:
            published = set()
        if all(unit.unit_id in published for unit in units):
            return []
        # Before allocating live workers, verify every existing publication.
        return [index for index, unit in enumerate(units) if not self.verify(unit)]

    def verify(self, unit) -> bool:
        """Verify publication and checksums, returning false for missing units."""
        return self._verified_unit(unit) is not None

    def evidence(self, unit) -> dict | None:
        verified = self._verified_unit(unit)
        if verified is None:
            return None
        _, document, checksum = verified
        return {"unit_id": unit.unit_id, "manifest_sha256": checksum,
                "task_id": str(unit.task_id), "start_index": unit.start_index, "stop_index": unit.stop_index,
                "runtime": document["runtime"], "runtime_identity": document["runtime_identity"]}

    def read(self, unit, *, expected_manifest_sha256=None) -> tuple[EpisodeTrace, ...] | None:
        verified = self._verified_unit(unit, expected_manifest_sha256)
        if verified is None:
            return None
        path, manifest, _ = verified
        packed = manifest.get("storage") == "packed"
        try:
            with ZipFile(path / _ARCHIVE) if packed else nullcontext() as archive:
                if packed:
                    # Read only streams by name. Never extract worker-controlled paths.
                    names = archive.namelist()
                    if len(names) != len(set(names)) or any(
                            member.compress_type != ZIP_STORED or member.file_size != member.compress_size
                            or member.flag_bits & 1 or Path(member.filename).is_absolute()
                            or ".." in Path(member.filename).parts for member in archive.infolist()):
                        raise ArtifactError("invalid packed rollout entries")
                base = Path() if packed else path
                traces = tuple(self.codec.decode(base / str(index), archive=archive)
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
        runtime, runtime_identity = plain(runtime), plain(runtime_identity)
        _validate_runtime(runtime, runtime_identity)
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{unit.unit_id}.", dir=self.root) as temporary:
            staging = Path(temporary) / "unit"
            staging.mkdir()
            packed = self.storage == "packed"
            with ZipFile(staging / _ARCHIVE, "x") if packed else nullcontext() as archive:
                base = Path() if packed else staging
                for trace in traces:
                    self.codec.encode(trace, base / str(trace.episode_context.rollout_index), archive=archive)
            files = file_inventory(staging)
            for record in files:
                with (staging / record["path"]).open("rb") as stream:
                    os.fsync(stream.fileno())
            for directory in sorted((path for path in staging.rglob("*") if path.is_dir()), reverse=True):
                _sync_directory(directory)
            atomic_json(staging / _MANIFEST, {
                **({"storage": "packed"} if packed else {}),
                "unit": unit.canonical(), "execution_sha256": self.execution_sha256, "files": files,
                "runtime": runtime, "runtime_identity": runtime_identity,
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
