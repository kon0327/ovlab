"""Dependency-light, read-only canonical readers used by report workers.

These readers validate recorded bytes without loading trace codecs, scientific
methods or presentation code. Workers must also mount canonical storage read-only.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .errors import ArtifactError

MAX_FILES = 100_000
MAX_TOTAL_BYTES = 1024 ** 4
MAX_DOCUMENT_BYTES = 64 * 1024 ** 2


def episode_duration_ns(metadata: Mapping) -> int | None:
    """Read elapsed runner time, falling back to paired UTC stamps on older traces."""
    if "episode_duration_monotonic_ns" in metadata:
        duration = metadata["episode_duration_monotonic_ns"]
        return duration if type(duration) is int and duration >= 0 else None
    start = metadata.get("episode_started_wall_time_utc_ns")
    end = metadata.get("episode_ended_wall_time_utc_ns")
    if type(start) is int and type(end) is int and 0 <= start <= end:
        return end - start
    return None


def plain(value):
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    return value


def canonical_bytes(value) -> bytes:
    try:
        return json.dumps(plain(value), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ArtifactError("artifact identity must contain finite JSON values") from exc


def digest(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def relative_path(value: str) -> str:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(ord(char) < 32 for char in value)):
        raise ArtifactError("artifact path must be a normalized relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) in {".", ""} or str(path) != value:
        raise ArtifactError("artifact path must be a normalized relative POSIX path")
    return value


def bounded_file(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    path = root / relative_path(relative)
    current = root
    for component in Path(relative).parts:
        current /= component
        if current.is_symlink():
            raise ArtifactError(f"artifact contains a symlink: {relative}")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ArtifactError(f"artifact file is missing or escapes its root: {relative}")
    if not stat.S_ISREG(path.stat().st_mode):
        raise ArtifactError(f"artifact entry is not a regular file: {relative}")
    return path


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _load_json(data):
    return json.loads(data, object_pairs_hook=_unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite JSON: {value}")))


def _read_document(path: str | Path, *, max_bytes: int) -> tuple[dict, bytes]:
    path = Path(path)
    try:
        if path.is_symlink() or path.stat().st_size > max_bytes:
            raise ValueError("document is a symlink or exceeds its byte limit")
        raw = path.read_bytes()
        value = _load_json(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("document must be an object")
        return value, raw
    except (OSError, UnicodeError, ValueError) as exc:
        raise ArtifactError(f"cannot read canonical JSON document: {path}: {exc}") from exc


def read_json(path: str | Path, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> dict:
    return _read_document(path, max_bytes=max_bytes)[0]


def read_json_with_sha256(path: str | Path, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> tuple[dict, str]:
    """Hash the exact bytes that produced the decoded document."""
    document, raw = _read_document(path, max_bytes=max_bytes)
    return document, hashlib.sha256(raw).hexdigest()


def _read_metric_stream(path: str | Path, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> tuple[list[dict], bytes]:
    path = Path(path)
    try:
        if path.is_symlink() or path.stat().st_size > max_bytes:
            raise ValueError("metrics exceed their byte limit or are a symlink")
        raw = path.read_bytes()
        rows = [_load_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError("metric row must be an object")
        return rows, raw
    except (OSError, UnicodeError, ValueError) as exc:
        raise ArtifactError(f"cannot read canonical metrics: {path}: {exc}") from exc


def read_metrics(path: str | Path, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> list[dict]:
    return _read_metric_stream(path, max_bytes=max_bytes)[0]


def _read_metric_results(path: Path) -> list[dict]:
    """Read a bounded evaluation result array from an inventory-checked path."""
    try:
        if path.stat().st_size > MAX_DOCUMENT_BYTES:
            raise ValueError("metric document exceeds byte limit")
        value = _load_json(path.read_text(encoding="utf-8"))
        if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
            raise ValueError("recorded metric results must be an array of objects")
        return value
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"cannot read recorded metric results: {path}") from exc


def file_inventory(root: str | Path, *, max_files: int = MAX_FILES,
                   max_total_bytes: int = MAX_TOTAL_BYTES, exclude=(),
                   allow_hardlinks: bool = True) -> tuple[dict, ...]:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ArtifactError(f"artifact root is unavailable: {root}")
    def scan_error(exc):
        raise ArtifactError(f"cannot enumerate complete artifact inventory: {exc}") from exc
    rows, total, entries = [], 0, 0
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=scan_error):
        dirs.sort()
        entries += len(dirs) + len(files)
        if entries > max_files * 4 + 1024:
            raise ArtifactError("artifact directory inventory exceeds configured entry limit")
        for name in [*dirs, *files]:
            path = Path(directory) / name
            if path.is_symlink():
                raise ArtifactError(f"artifact contains a symlink: {path.relative_to(root).as_posix()}")
        for name in sorted(files):
            path = Path(directory) / name
            relative = relative_path(path.relative_to(root).as_posix())
            if relative in exclude:
                continue
            path = bounded_file(root, relative)
            status = path.stat()
            if not allow_hardlinks and status.st_nlink != 1:
                raise ArtifactError(f"report output contains a hard link: {relative}")
            size = status.st_size
            total += size
            if len(rows) >= max_files or total > max_total_bytes:
                raise ArtifactError("artifact inventory exceeds configured file or byte limits")
            rows.append({"path": relative, "size_bytes": size, "sha256": sha256(path)})
    return tuple(sorted(rows, key=lambda row: row["path"]))


def verify_inventory(root: str | Path, rows, *, exact: bool = False, exclude=(),
                     max_files: int = MAX_FILES, max_total_bytes: int = MAX_TOTAL_BYTES,
                     allow_hardlinks: bool = True) -> tuple[dict, ...]:
    if not isinstance(rows, (tuple, list)) or len(rows) > max_files:
        raise ArtifactError("artifact file inventory is invalid or exceeds its file limit")
    expected, seen, total = [], set(), 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ArtifactError("artifact file inventory entry must be an object")
        relative = relative_path(row.get("path"))
        size = row.get("size_bytes", row.get("size"))
        checksum = row.get("sha256")
        if relative in seen or type(size) is not int or size < 0 or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ArtifactError("artifact file inventory contains an invalid or duplicate entry")
        total += size
        if total > max_total_bytes:
            raise ArtifactError("artifact inventory exceeds configured byte limit")
        path = bounded_file(Path(root), relative)
        if not allow_hardlinks and path.stat().st_nlink != 1:
            raise ArtifactError(f"report output contains a hard link: {relative}")
        if path.stat().st_size != size or sha256(path) != checksum:
            raise ArtifactError(f"artifact file checksum mismatch: {relative}")
        seen.add(relative)
        expected.append({"path": relative, "size_bytes": size, "sha256": checksum})
    if exact:
        actual = file_inventory(root, max_files=max_files, max_total_bytes=max_total_bytes, exclude=exclude,
                                allow_hardlinks=allow_hardlinks)
        if {row["path"] for row in actual} != seen:
            raise ArtifactError("artifact contains missing or unexpected files")
    return tuple(expected)


def verify_training_run(root: str | Path) -> dict:
    root = Path(root).resolve()
    manifest = read_json(bounded_file(root, "manifest.json"))
    if manifest.get("schema_version") != "ovlab.training-run/v1" or manifest.get("status") != "completed":
        raise ArtifactError("training reports require a finalized completed training run")
    rows = verify_inventory(root, manifest.get("files"))
    required = {"training-plan.json", "result.json", "metrics.jsonl"}
    if (root / "data-flow.json").exists():
        required.add("data-flow.json")
    if not required.issubset({row["path"] for row in rows}):
        raise ArtifactError("training report source is absent from the finalized inventory")
    return manifest


def verify_evaluation_run(root: str | Path, *, allow_partial: bool = False) -> dict:
    root = Path(root).resolve()
    started = read_json(bounded_file(root, "manifest.started.json"))
    finals = [name for name in ("manifest.completed.json", "manifest.failed.json") if (root / name).exists()]
    if len(finals) > 1:
        raise ArtifactError("canonical evaluation contains multiple final manifests")
    if not finals:
        if not allow_partial:
            raise ArtifactError("evaluation reports require a finalized canonical run")
        file_inventory(root)
        return started
    final = read_json(bounded_file(root, finals[0]))
    if (finals[0] == "manifest.completed.json" and final.get("status") != "completed") or (
            finals[0] == "manifest.failed.json" and final.get("status") not in {"failed", "aborted", "interrupted"}):
        raise ArtifactError("evaluation final manifest has an invalid status")
    integrity = read_json(bounded_file(root, "integrity.json"))
    if integrity.get("schema_version") != "ovlab-integrity/1.0.0" or integrity.get("algorithm") != "sha256":
        raise ArtifactError("canonical evaluation integrity schema or algorithm is unsupported")
    # Historical writers explicitly excluded unfinished temporary files.
    temporary = tuple(row["path"] for row in file_inventory(root) if row["path"].endswith(".tmp"))
    verify_inventory(root, integrity.get("files"), exact=True, exclude=("integrity.json", *temporary))
    return {**started, **final}


def canonical_inputs(root: str | Path, **limits) -> tuple[dict, ...]:
    """Record every canonical byte, including the sealing inventory itself."""
    return file_inventory(root, **limits)


def open_training_run(root: str | Path):
    from ovlab_report_sdk.runtime import CanonicalRunView
    root = Path(root).resolve()
    manifest = verify_training_run(root)
    return CanonicalRunView("train", str(manifest.get("run_id", root.name)),
                            str(manifest["schema_version"]), root, manifest,
                            tuple(read_metrics(root / "metrics.jsonl")))


def open_evaluation_run(root: str | Path, *, allow_partial: bool = False):
    from ovlab_report_sdk.runtime import CanonicalRunView
    root = Path(root).resolve()
    manifest = verify_evaluation_run(root, allow_partial=allow_partial)
    metrics = []
    for path in sorted(root.rglob("metrics.*.json")):
        path = bounded_file(root, path.relative_to(root).as_posix())
        metrics.extend(_read_metric_results(path))
    return CanonicalRunView("evaluate", str(manifest.get("run_id", root.name)),
                            str(manifest.get("schema_version", "ovlab-run/1.0.0")), root, manifest, tuple(metrics))


# Reader spellings retained for presentation code moved out of the runner.
_read_json = read_json
_read_metrics = read_metrics
_verify_training_run = verify_training_run
