"""Dependency-light host resolution for immutable policy checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Callable, Mapping
from urllib.parse import quote
from urllib.request import Request, urlopen

from .schema import validate
from .strict_yaml import load


_REVISION = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RESOURCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DOWNLOAD_CHUNK_BYTES = 8 * 1024 * 1024
_DOWNLOAD_REPORT_BYTES = 256 * 1024 * 1024

ProgressCallback = Callable[[str], None]


from ovlab_policy_sdk.training_errors import CheckpointResolutionError


@dataclass(frozen=True, slots=True)
class CheckpointSpec:
    resource_id: str
    repo_id: str
    revision: str
    expected_sha256: str
    files: tuple[tuple[str, int, str], ...]

    def __post_init__(self) -> None:
        if _RESOURCE_ID.fullmatch(self.resource_id) is None or not self.repo_id:
            raise CheckpointResolutionError(
                "checkpoint ID must be path-safe and repository must be non-empty"
            )
        if _REVISION.fullmatch(self.revision) is None:
            raise CheckpointResolutionError(
                f"checkpoint {self.resource_id!r} requires a pinned 40-character revision"
            )
        if _SHA256.fullmatch(self.expected_sha256) is None:
            raise CheckpointResolutionError(
                f"checkpoint {self.resource_id!r} requires an aggregate SHA-256"
            )
        if not self.files:
            raise CheckpointResolutionError(
                f"checkpoint {self.resource_id!r} requires a verifiable file manifest"
            )
        manifest_lines = []
        for relative, size, digest in self.files:
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or not relative:
                raise CheckpointResolutionError(f"unsafe checkpoint manifest path: {relative}")
            if type(size) is not int or size < 0:
                raise CheckpointResolutionError(f"checkpoint size must be nonnegative: {relative}")
            if _SHA256.fullmatch(digest) is None:
                raise CheckpointResolutionError(f"invalid checkpoint file SHA-256: {relative}")
            manifest_lines.append(f"{relative} {size} {digest}\n")
        aggregate = hashlib.sha256("".join(manifest_lines).encode("utf-8")).hexdigest()
        if aggregate != self.expected_sha256:
            raise CheckpointResolutionError(
                f"checkpoint {self.resource_id!r} registry aggregate SHA-256 is inconsistent"
            )


@dataclass(frozen=True, slots=True)
class LatestCheckpointSelection:
    resource_id: str
    repo_id: str
    mode: str


def _selection_from_entry(resource_id: str, entry: Mapping[str, object]) -> CheckpointSpec | LatestCheckpointSelection:
    repo_id = str(entry["repo_id"])
    revision = entry.get("revision", "local/main")
    if revision in {"local/main", "remote/main"}:
        return LatestCheckpointSelection(resource_id, repo_id, str(revision))
    artifact_files = entry.get("files") or entry["artifact"]["files"]  # type: ignore[index]
    files = tuple(
        (str(name), int(identity["size"]), str(identity["sha256"]))
        for name, identity in artifact_files.items()  # type: ignore[union-attr]
    )
    return CheckpointSpec(
        resource_id=resource_id, repo_id=repo_id, revision=str(entry["revision"]),
        expected_sha256=str(entry["expected_sha256"]), files=files,
    )


@dataclass(frozen=True, slots=True)
class ResolvedCheckpoint:
    spec: CheckpointSpec
    host_path: Path
    container_path: str
    source_kind: str
    verified_file_count: int
    materialized_without_copy: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "checkpoint_id": self.spec.resource_id,
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "expected_sha256": self.spec.expected_sha256,
            "host_path": str(self.host_path),
            "container_path": self.container_path,
            "source_kind": self.source_kind,
            "verified_file_count": self.verified_file_count,
            "materialized_without_copy": self.materialized_without_copy,
        }


@dataclass(frozen=True, slots=True)
class ResolvedTrainingCheckpoint:
    """Verified base-plus-artifact handoff for a finalized Gate I checkpoint."""

    checkpoint_id: str
    kind: str
    bundle_host_path: Path
    bundle_container_path: str
    base: ResolvedCheckpoint
    merge_status: str
    expected_loader: str
    training_run_id: str

    def as_dict(self) -> dict[str, object]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "kind": self.kind,
            "bundle_host_path": str(self.bundle_host_path),
            "bundle_container_path": self.bundle_container_path,
            "base_checkpoint": self.base.as_dict(),
            "merge_status": self.merge_status,
            "expected_loader": self.expected_loader,
            "training_run_id": self.training_run_id,
            "dataset_required": False,
            "training_runtime_started": False,
        }


def _merge(parent: dict[str, object], child: dict[str, object]) -> dict[str, object]:
    result = dict(parent)
    for key, value in child.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)  # type: ignore[arg-type]
        else:
            result[key] = value
    return result


def _inside(path: Path, root: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise CheckpointResolutionError(f"{label} escapes the OVLAB configuration root: {path}")
    return resolved


def _composed(path: Path, config_root: Path, expected_kind: str, stack=()) -> dict[str, object]:
    """Compatibility wrapper using the shared bounded configuration composer."""
    from .config_bundle import ConfigBundleBuilder
    from .config_references import ConfigReferences
    config_root = Path(config_root).resolve()
    root = config_root.parent
    refs = ConfigReferences(root)
    try:
        return ConfigBundleBuilder(root).load_component(refs.reference(path), expected_kind, validate_document=False)
    except (ValueError, KeyError) as exc:
        raise CheckpointResolutionError(str(exc)) from exc


def checkpoint_spec(repository_root: Path, experiment: str | Path) -> CheckpointSpec | LatestCheckpointSelection:
    """Resolve explicit experiment policy/catalog references, including plugin URIs."""
    from .config_bundle import ConfigBundleBuilder
    from .config_references import ConfigReferences
    root = Path(repository_root).resolve()
    refs = ConfigReferences(root)
    builder = ConfigBundleBuilder(root)
    path = Path(experiment)
    if not path.is_absolute():
        path = refs.source(str(experiment))
    kind = load(path).get("kind")
    if kind not in {"experiment", "deployment"}:
        raise CheckpointResolutionError("checkpoint selection requires an evaluation or deployment config")
    experiment_doc = builder.load_component(refs.reference(path), kind, validate_document=False)
    try:
        policy = builder.load_component(experiment_doc["components"]["policy"], "policy", validate_document=False)
        resource_id = str(policy["settings"]["checkpoint_id"])
        registry = builder.load_component(experiment_doc["resources"]["registry"], "resource_registry", validate_document=False)
        return _selection_from_entry(resource_id, registry["checkpoints"][resource_id])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointResolutionError("experiment has an invalid checkpoint selection") from exc


def registered_checkpoint_catalog(repository_root: Path) -> dict[str, object]:
    """Compose explicitly declared catalogs without choosing a model family.

    Local entries override project defaults by ID. Conflicting project defaults
    require an explicit experiment catalog instead of depending on load order.
    """
    from .config_bundle import ConfigBundleBuilder
    from .policy_plugins import registry_document
    root = Path(repository_root).resolve()
    builder = ConfigBundleBuilder(root)
    document = registry_document(root)
    merged = {"schema_version": "0.1.0", "kind": "resource_registry", "checkpoints": {}, "repositories": {}}
    for project_id, project in document.get("projects", {}).items():
        catalogs = project.get("checkpoint_catalogs", [])
        for relative in catalogs:
            reference = relative if str(relative).startswith("plugin:") else f"plugin://{project_id}/{relative}"
            catalog = builder.load_component(reference, "resource_registry", validate_document=False)
            for resource_id, entry in catalog["checkpoints"].items():
                existing = merged["checkpoints"].get(resource_id)
                if existing is not None and existing != entry:
                    raise CheckpointResolutionError(f"conflicting plugin checkpoint {resource_id!r}; select an explicit experiment resource catalog")
                merged["checkpoints"][resource_id] = entry
            merged["repositories"].update(catalog.get("repositories", {}))
    local = root / "configs/resources/registry.yaml"
    if local.is_file():
        catalog = builder.load_component("resources/registry.yaml", "resource_registry", validate_document=False)
        merged["checkpoints"].update(catalog["checkpoints"])
        merged["repositories"].update(catalog.get("repositories", {}))
    return merged


def checkpoint_spec_by_id(repository_root: Path, resource_id: str) -> CheckpointSpec | LatestCheckpointSelection:
    """Resolve a local or registered project checkpoint by its logical ID."""
    registry = registered_checkpoint_catalog(repository_root)
    try:
        return _selection_from_entry(resource_id, registry["checkpoints"][resource_id])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointResolutionError(
            f"registry entry {resource_id!r} has an invalid checkpoint selection"
        ) from exc


def local_checkpoint_override(profile: str | Path | None, resource_id: str) -> Path | None:
    if profile is None:
        return None
    profile_path = Path(profile).expanduser().resolve()
    if not profile_path.is_file():
        raise CheckpointResolutionError(f"local profile does not exist: {profile_path}")
    document = load(profile_path)
    validate(document, str(profile_path), "local_profile")
    try:
        value = document.get("resources", {}).get("checkpoints", {}).get(resource_id, {}).get("local_path")
    except AttributeError as exc:
        raise CheckpointResolutionError("local profile checkpoint resources must be mappings") from exc
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        raise CheckpointResolutionError(
            f"local checkpoint override for {resource_id!r} must be an absolute path"
        )
    return path.resolve()


def _hf_snapshot(cache_root: Path, spec: CheckpointSpec) -> Path:
    hub = cache_root / "hub" if (cache_root / "hub").is_dir() else cache_root
    repository = "models--" + spec.repo_id.replace("/", "--")
    return hub / repository / "snapshots" / spec.revision


def latest_checkpoint_revision(repo_id: str, global_cache: Path, *, offline: bool = False) -> str:
    """Resolve a moving model selector to one immutable commit before loading it."""
    hub = global_cache / "hub" if (global_cache / "hub").is_dir() else global_cache
    cached_ref = hub / ("models--" + repo_id.replace("/", "--")) / "refs" / "main"
    if offline:
        revision = cached_ref.read_text(encoding="utf-8").strip() if cached_ref.is_file() else ""
        if _REVISION.fullmatch(revision) is None:
            raise CheckpointResolutionError(
                f"latest revision for {repo_id} is unknown offline; cache its main ref or provide a revision"
            )
        return revision
    headers = {"User-Agent": "OpenVLABenchmark/0.1 checkpoint-resolver"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    api = f"https://huggingface.co/api/models/{quote(repo_id, safe='/')}/revision/main"
    try:
        with urlopen(Request(api, headers=headers), timeout=60) as response:
            revision = json.load(response).get("sha")
    except Exception as exc:
        raise CheckpointResolutionError(f"failed to resolve latest revision for {repo_id}") from exc
    if not isinstance(revision, str) or _REVISION.fullmatch(revision) is None:
        raise CheckpointResolutionError(f"Hugging Face returned no immutable latest revision for {repo_id}")
    return revision


def checkpoint_spec_from_snapshot(resource_id: str, repo_id: str, revision: str, snapshot: Path) -> CheckpointSpec:
    """Record actual bytes when a profile deliberately omits a pinned manifest."""
    files = tuple(
        (path.relative_to(snapshot).as_posix(), path.stat().st_size, _sha256(path))
        for path in sorted(snapshot.rglob("*")) if path.is_file()
    )
    if not files:
        raise CheckpointResolutionError(f"checkpoint snapshot is empty: {snapshot}")
    aggregate = hashlib.sha256(
        "".join(f"{name} {size} {digest}\n" for name, size, digest in files).encode("utf-8")
    ).hexdigest()
    return CheckpointSpec(resource_id, repo_id, revision, aggregate, files)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _human_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{int(amount)} {unit}" if unit == "B" else f"{amount:.1f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def _notify(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def verify_checkpoint(
    spec: CheckpointSpec,
    snapshot: Path,
    *,
    progress: ProgressCallback | None = None,
) -> int:
    root = snapshot.resolve()
    if not root.is_dir():
        raise CheckpointResolutionError(f"checkpoint snapshot does not exist: {root}")
    manifest_lines = []
    for index, (relative, expected_size, expected_digest) in enumerate(spec.files, start=1):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise CheckpointResolutionError(f"unsafe checkpoint manifest path: {relative}")
        candidate = root / path
        if not candidate.is_file():
            raise CheckpointResolutionError(f"checkpoint file is missing: {relative}")
        actual_size = candidate.stat().st_size
        if actual_size != expected_size:
            raise CheckpointResolutionError(
                f"checkpoint size mismatch for {relative}: expected {expected_size}, got {actual_size}"
            )
        actual_digest = _sha256(candidate)
        if actual_digest != expected_digest:
            raise CheckpointResolutionError(
                f"checkpoint SHA-256 mismatch for {relative}: expected {expected_digest}, got {actual_digest}"
            )
        _notify(
            progress,
            f"Verified [{index}/{len(spec.files)}] {relative} ({_human_bytes(actual_size)}).",
        )
        manifest_lines.append(f"{relative} {expected_size} {expected_digest}\n")
    aggregate = hashlib.sha256("".join(manifest_lines).encode("utf-8")).hexdigest()
    if aggregate != spec.expected_sha256:
        raise CheckpointResolutionError(
            f"checkpoint aggregate SHA-256 mismatch: expected {spec.expected_sha256}, got {aggregate}"
        )
    return len(spec.files)


def _link_snapshot(source: Path, destination: Path) -> None:
    """Create a self-contained snapshot using hard links, never weight copies."""
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        for source_path in sorted(source.rglob("*")):
            relative = source_path.relative_to(source)
            target = temporary / relative
            if source_path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not source_path.is_file():
                raise CheckpointResolutionError(f"unsupported checkpoint entry: {source_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source_path.resolve(), target)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise CheckpointResolutionError(
                        "global Hugging Face cache and OVLAB managed storage are on different filesystems; "
                        "cannot reuse the snapshot without copying"
                    ) from exc
                raise
        temporary.chmod(0o755)
        for directory in (path for path in temporary.rglob("*") if path.is_dir()):
            directory.chmod(0o755)
        os.rename(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _has_external_symlinks(snapshot: Path) -> bool:
    root = snapshot.resolve()
    for path in snapshot.rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            return True
    return False


def _same_snapshot_files(first: Path, second: Path) -> bool:
    """Only reuse a snapshot when every file, including optional files, is shared."""
    try:
        left = {p.relative_to(first) for p in first.rglob('*') if p.is_file()}
        right = {p.relative_to(second) for p in second.rglob('*') if p.is_file()}
        return left == right and all(os.path.samefile(first / p, second / p) for p in left)
    except (FileNotFoundError, OSError):
        return False


def _prepare_mount_snapshot(snapshot: Path) -> None:
    """Make managed directories traversable without changing hard-linked cache files."""
    snapshot.chmod(0o755)
    for path in snapshot.rglob("*"):
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file() and not (path.stat().st_mode & 0o004):
            raise CheckpointResolutionError(
                f"checkpoint file is not readable by the non-root policy container: {path}"
            )


def _download_snapshot(
    repo_id: str,
    revision: str,
    destination: Path,
    *,
    progress: ProgressCallback | None = None,
) -> None:
    """Download one immutable Hugging Face revision using only the Python standard library."""
    headers = {"User-Agent": "OpenVLABenchmark/0.1 checkpoint-resolver"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    api = (
        f"https://huggingface.co/api/models/{quote(repo_id, safe='/')}/revision/"
        f"{quote(revision)}"
    )
    _notify(progress, f"Querying Hugging Face metadata for {repo_id}@{revision}.")
    try:
        with urlopen(Request(api, headers=headers), timeout=60) as response:
            metadata = json.load(response)
    except Exception as exc:
        raise CheckpointResolutionError(
            f"failed to query Hugging Face checkpoint {repo_id}@{revision}"
        ) from exc
    siblings = metadata.get("siblings")
    if metadata.get("sha") != revision:
        raise CheckpointResolutionError(
            f"Hugging Face resolved {repo_id}@{revision} to unexpected revision {metadata.get('sha')!r}"
        )
    filenames = sorted(
        item.get("rfilename") for item in siblings or []
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
    )
    if not filenames:
        raise CheckpointResolutionError(f"Hugging Face returned no files for {repo_id}@{revision}")
    declared_sizes = {
        item["rfilename"]: item.get("size")
        for item in siblings or []
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
    }
    _notify(progress, f"Downloading {len(filenames)} checkpoint files from {repo_id}.")
    for index, filename in enumerate(filenames, start=1):
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise CheckpointResolutionError(f"Hugging Face returned unsafe path: {filename}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://huggingface.co/{quote(repo_id, safe='/')}/resolve/"
            f"{quote(revision)}/{quote(filename, safe='/')}?download=true"
        )
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response, target.open("xb") as stream:
                header_size = response.headers.get("Content-Length")
                declared_size = declared_sizes.get(filename)
                total = (
                    int(header_size)
                    if header_size is not None and str(header_size).isdigit()
                    else declared_size if type(declared_size) is int and declared_size >= 0
                    else None
                )
                total_label = "unknown size" if total is None else _human_bytes(total)
                _notify(progress, f"[{index}/{len(filenames)}] {filename}: starting ({total_label}).")
                downloaded = 0
                next_report = _DOWNLOAD_REPORT_BYTES
                while True:
                    block = response.read(_DOWNLOAD_CHUNK_BYTES)
                    if not block:
                        break
                    stream.write(block)
                    downloaded += len(block)
                    if downloaded >= next_report:
                        if total is None:
                            detail = _human_bytes(downloaded)
                        else:
                            percentage = min(100.0, downloaded * 100.0 / total) if total else 100.0
                            detail = (
                                f"{_human_bytes(downloaded)} / {_human_bytes(total)} "
                                f"({percentage:.1f}%)"
                            )
                        _notify(progress, f"[{index}/{len(filenames)}] {filename}: {detail}.")
                        next_report = downloaded + _DOWNLOAD_REPORT_BYTES
                if total is not None and downloaded != total:
                    raise CheckpointResolutionError(
                        f"downloaded size mismatch for {filename}: expected {total}, got {downloaded}"
                    )
                _notify(
                    progress,
                    f"[{index}/{len(filenames)}] {filename}: {_human_bytes(downloaded)} complete.",
                )
        except Exception as exc:
            if isinstance(exc, CheckpointResolutionError):
                raise
            raise CheckpointResolutionError(f"failed to download checkpoint file {filename}") from exc


class CheckpointResolver:
    """Apply deterministic source precedence and return one verified mount source."""

    def __init__(
        self,
        *,
        global_cache: Path,
        managed_cache: Path,
        downloader: Callable[[str, str, Path], None] | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.global_cache = global_cache.expanduser().resolve()
        self.managed_cache = managed_cache.expanduser().resolve()
        self.downloader = downloader
        self.progress = progress

    def resolve_latest(
        self, resource_id: str, repo_id: str, *, local_path: Path | None = None,
        mode: str = "local/main", allow_download: bool = False,
    ) -> ResolvedCheckpoint:
        if mode not in {"local/main", "remote/main"}:
            raise CheckpointResolutionError(f"unknown checkpoint revision mode: {mode}")
        revision = latest_checkpoint_revision(repo_id, self.global_cache, offline=mode == "local/main")
        _notify(self.progress, f"Latest checkpoint revision for {repo_id}: {revision}.")
        managed_snapshot = self.managed_cache / resource_id / revision
        hub = self.global_cache / "hub" if (self.global_cache / "hub").is_dir() else self.global_cache
        global_snapshot = hub / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
        matching_local = local_path if local_path is not None and local_path.name == revision else None
        for candidate in (global_snapshot, matching_local, managed_snapshot):
            if candidate is not None and candidate.is_dir():
                spec = checkpoint_spec_from_snapshot(resource_id, repo_id, revision, candidate)
                return self.resolve(spec, local_path=matching_local, offline=True)
        if mode == "local/main" or not allow_download:
            raise CheckpointResolutionError(
                f"checkpoint {repo_id}@{revision} selected by {mode} is unavailable locally; "
                "cache it first or use remote/main with download enabled"
            )
        self.managed_cache.mkdir(parents=True, exist_ok=True)
        lock_path = self.managed_cache / ".download.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not managed_snapshot.is_dir():
                managed_snapshot.parent.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix=f".{revision}.", dir=managed_snapshot.parent))
                try:
                    if self.downloader is None:
                        _download_snapshot(repo_id, revision, temporary, progress=self.progress)
                    else:
                        self.downloader(repo_id, revision, temporary)
                    spec = checkpoint_spec_from_snapshot(resource_id, repo_id, revision, temporary)
                    verify_checkpoint(spec, temporary, progress=self.progress)
                    os.rename(temporary, managed_snapshot)
                except Exception:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
        spec = checkpoint_spec_from_snapshot(resource_id, repo_id, revision, managed_snapshot)
        return self.resolve(spec, offline=True)

    def resolve(
        self,
        spec: CheckpointSpec,
        *,
        local_path: Path | None = None,
        offline: bool = False,
    ) -> ResolvedCheckpoint:
        _notify(
            self.progress,
            f"Resolving checkpoint {spec.resource_id!r} ({spec.repo_id}@{spec.revision}).",
        )
        if local_path is not None and not local_path.is_dir():
            raise CheckpointResolutionError(f"explicit local checkpoint directory is missing: {local_path}")
        managed_snapshot = self.managed_cache / spec.resource_id / spec.revision
        candidates = (
            ("local-profile", local_path),
            ("global-huggingface-cache", _hf_snapshot(self.global_cache, spec)),
            ("ovlab-managed-cache", managed_snapshot),
        )
        for source_kind, candidate in candidates:
            if candidate is None or not candidate.is_dir():
                continue
            needs_materialization = (
                source_kind != "ovlab-managed-cache" or _has_external_symlinks(candidate)
            )
            managed_is_same = (
                needs_materialization
                and managed_snapshot.is_dir()
                and _same_snapshot_files(candidate, managed_snapshot)
            )
            verification_source = managed_snapshot if managed_is_same else candidate
            _notify(
                self.progress,
                f"Found checkpoint in {source_kind}; verifying {len(spec.files)} files.",
            )
            count = verify_checkpoint(spec, verification_source, progress=self.progress)
            materialized = False
            selected = candidate.resolve()
            if needs_materialization and source_kind == "ovlab-managed-cache":
                raise CheckpointResolutionError(
                    f"managed checkpoint contains symlinks outside its snapshot: {candidate}"
                )
            if needs_materialization:
                self.managed_cache.mkdir(parents=True, exist_ok=True)
                lock_path = self.managed_cache / ".resolve.lock"
                with lock_path.open("a+b") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    if not managed_snapshot.exists():
                        managed_snapshot.parent.mkdir(parents=True, exist_ok=True)
                        _link_snapshot(candidate, managed_snapshot)
                    elif not _same_snapshot_files(candidate, managed_snapshot):
                        # The registry can pin a subset while plugins consume more
                        # files. Never silently substitute a different snapshot.
                        full = checkpoint_spec_from_snapshot(spec.resource_id, spec.repo_id, spec.revision, candidate)
                        cached = checkpoint_spec_from_snapshot(spec.resource_id, spec.repo_id, spec.revision, managed_snapshot)
                        if full.files != cached.files:
                            variant = managed_snapshot.parent / (spec.revision + '.variants') / full.expected_sha256
                            variant.parent.mkdir(parents=True, exist_ok=True)
                            if not variant.exists():
                                _link_snapshot(candidate, variant)
                            actual = checkpoint_spec_from_snapshot(spec.resource_id, spec.repo_id, spec.revision, variant)
                            if actual.files != full.files:
                                raise CheckpointResolutionError('managed checkpoint variant differs from its complete content identity')
                            managed_snapshot = variant
                selected = managed_snapshot.resolve()
                materialized = True
            _prepare_mount_snapshot(selected)
            _notify(self.progress, f"Checkpoint {spec.resource_id!r} is verified and ready.")
            return ResolvedCheckpoint(
                spec=spec,
                host_path=selected,
                container_path=f"/checkpoints/resolved/{spec.resource_id}",
                source_kind=source_kind,
                verified_file_count=count,
                materialized_without_copy=materialized,
            )
        if offline:
            raise CheckpointResolutionError(
                f"checkpoint {spec.resource_id!r} is unavailable in global cache, local profile, "
                "and OVLAB managed cache while --offline is active"
            )
        self.managed_cache.mkdir(parents=True, exist_ok=True)
        lock_path = self.managed_cache / ".download.lock"
        with lock_path.open("a+b") as lock:
            _notify(self.progress, "Waiting for the managed checkpoint download lock.")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not managed_snapshot.exists():
                managed_snapshot.parent.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(
                    prefix=f".{spec.revision}.", dir=managed_snapshot.parent
                ))
                try:
                    _notify(
                        self.progress,
                        f"Checkpoint {spec.resource_id!r} was not found locally; starting download.",
                    )
                    if self.downloader is None:
                        _download_snapshot(
                            spec.repo_id,
                            spec.revision,
                            temporary,
                            progress=self.progress,
                        )
                    else:
                        self.downloader(spec.repo_id, spec.revision, temporary)
                    _notify(
                        self.progress,
                        f"Download complete; verifying {len(spec.files)} files and SHA-256 hashes.",
                    )
                    count = verify_checkpoint(spec, temporary, progress=self.progress)
                    os.rename(temporary, managed_snapshot)
                except Exception:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
            else:
                _notify(
                    self.progress,
                    "Another resolver populated the managed checkpoint; verifying it now.",
                )
                count = verify_checkpoint(spec, managed_snapshot, progress=self.progress)
        _prepare_mount_snapshot(managed_snapshot)
        _notify(self.progress, f"Checkpoint {spec.resource_id!r} is verified and ready.")
        return ResolvedCheckpoint(
            spec=spec,
            host_path=managed_snapshot.resolve(),
            container_path=f"/checkpoints/resolved/{spec.resource_id}",
            source_kind="ovlab-managed-download",
            verified_file_count=count,
            materialized_without_copy=False,
        )


def default_global_cache(environment: Mapping[str, str]) -> Path:
    value = (
        environment.get("HF_HUB_CACHE")
        or environment.get("HUGGINGFACE_HUB_CACHE")
        or environment.get("HF_HOME")
    )
    return Path(value).expanduser() if value else Path.home() / ".cache/huggingface"


def resolve_finalized_training_checkpoint(
    repository_root: Path,
    model_data_root: Path,
    checkpoint_id: str,
    *,
    global_cache: Path | None = None,
    local_base_path: Path | None = None,
    progress: ProgressCallback | None = None,
) -> ResolvedTrainingCheckpoint:
    """Resolve an immutable training bundle and its pinned base without network.

    This is the deployment handoff boundary: it accepts only content-derived
    finalized IDs, independently verifies the bundle, and delegates base-model
    resolution to the pre-existing checkpoint resolver in strict offline mode.
    It never examines training staging directories or starts a trainer.
    """
    if re.fullmatch(r"checkpoint-[0-9a-f]{32}", checkpoint_id) is None:
        raise CheckpointResolutionError(
            "trained checkpoint selection requires an immutable checkpoint-<32 hex> ID; aliases are not accepted"
        )
    # Local import avoids coupling the existing Hugging Face resolver to the
    # training domain at module import time.
    from .training_runs import CheckpointBundleStore

    root = model_data_root.expanduser().resolve()
    store = CheckpointBundleStore(root)
    try:
        store.verify(checkpoint_id)
        inspection = store.inspect(checkpoint_id)
    except Exception as exc:
        raise CheckpointResolutionError(
            f"trained checkpoint is not finalized and verified: {checkpoint_id}: {exc}"
        ) from exc
    checkpoint = inspection.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise CheckpointResolutionError("trained checkpoint document is missing")
    kind = str(checkpoint.get("kind"))
    if kind not in {"peft_adapter", "full_checkpoint", "derived_checkpoint"}:
        raise CheckpointResolutionError(f"unsupported trained checkpoint kind: {kind!r}")
    if kind == "peft_adapter" and checkpoint.get("merge_status") != "unmerged":
        raise CheckpointResolutionError("Gate I PEFT deployment requires an unmerged adapter bundle")
    base_identity = checkpoint.get("base_checkpoint")
    if not isinstance(base_identity, dict):
        raise CheckpointResolutionError("trained checkpoint omits its immutable base dependency")
    resource_id = str(base_identity.get("resource_id", ""))
    try:
        spec = checkpoint_spec_by_id(repository_root, resource_id)
    except CheckpointResolutionError as exc:
        raise CheckpointResolutionError(
            f"trained checkpoint base dependency is incompatible with registry resource {resource_id!r}: {exc}"
        ) from exc
    if base_identity.get("revision_selection") in {"local/main", "remote/main", "latest"} or isinstance(spec, LatestCheckpointSelection):
        revision = base_identity.get("revision")
        if base_identity.get("repository") != spec.repo_id or not isinstance(revision, str) or _REVISION.fullmatch(revision) is None:
            raise CheckpointResolutionError("trained checkpoint has an invalid resolved base revision")
        cache_root = (global_cache or default_global_cache(os.environ)).expanduser().resolve()
        managed_snapshot = root / "checkpoints" / "huggingface" / resource_id / revision
        hub = cache_root / "hub" if (cache_root / "hub").is_dir() else cache_root
        global_snapshot = hub / ("models--" + spec.repo_id.replace("/", "--")) / "snapshots" / revision
        candidates = (global_snapshot, local_base_path, managed_snapshot)
        for candidate in candidates:
            if candidate is None or not candidate.is_dir():
                continue
            if candidate == local_base_path and candidate.name != revision:
                continue
            candidate_spec = checkpoint_spec_from_snapshot(resource_id, spec.repo_id, revision, candidate)
            if candidate_spec.expected_sha256 == base_identity.get("aggregate_sha256"):
                spec = candidate_spec
                break
        else:
            raise CheckpointResolutionError(
                f"resolved base checkpoint {resource_id}@{revision} is unavailable or changed"
            )
    else:
        expected = {
            "resource_id": spec.resource_id,
            "repository": spec.repo_id,
            "revision": spec.revision,
            "aggregate_sha256": spec.expected_sha256,
        }
        if any(base_identity.get(key) != value for key, value in expected.items()):
            raise CheckpointResolutionError(
                f"trained checkpoint base dependency is incompatible with registry resource {resource_id!r}"
            )
    resolver = CheckpointResolver(
        global_cache=(global_cache or default_global_cache(os.environ)).expanduser().resolve(),
        managed_cache=root / "checkpoints" / "huggingface",
        progress=progress,
    )
    base = resolver.resolve(spec, local_path=local_base_path, offline=True)
    bundle_path = Path(str(inspection["host_path"])).resolve()
    return ResolvedTrainingCheckpoint(
        checkpoint_id=checkpoint_id,
        kind=kind,
        bundle_host_path=bundle_path,
        bundle_container_path=f"/checkpoints/trained/{checkpoint_id}",
        base=base,
        merge_status=str(checkpoint.get("merge_status")),
        expected_loader=str(checkpoint.get("expected_loader")),
        training_run_id=str(checkpoint.get("training_run_id")),
    )
