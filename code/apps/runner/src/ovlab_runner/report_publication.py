"""Generic report compatibility, immutable caching and atomic publication.

The selected module renders only inside core-owned staging. Its returned
inventory must describe every regular output file. Canonical storage must be
mounted read-only by the worker; before/after checks also detect accidental writes.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .canonical_readers import (
    MAX_FILES, MAX_TOTAL_BYTES, canonical_bytes, canonical_inputs, digest,
    file_inventory, open_evaluation_run, open_training_run, plain, relative_path, verify_inventory,
)
from .errors import ArtifactError, ReportingRendererError
from .report_verification import BUNDLE_SCHEMA, verify_report_bundle

PUBLISHER_CONTRACT = "ovlab.report-publisher/1"
SDK_CONTRACT = "ovlab-report-sdk/1"
_LOCATION_FIELDS = frozenset({
    "path", "root", "project_root", "source_root", "runtime_root", "artifact_root",
    "artifact_path", "bundle_path", "entrypoint_path", "local_path", "location",
})


def _selection_identity(value):
    """Exclude acquisition locations, retaining locked content/source identity."""
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArtifactError("selected report identity keys must be strings")
            # Provider-owned JSON is opaque. A title starting with '/' or a
            # setting named 'path' is not an acquisition location, and the
            # complete recorded controls must survive exact-image replay.
            if key in {"settings", "config", "definition"}:
                result[key] = plain(item)
                continue
            if key in _LOCATION_FIELDS and isinstance(item, (str, Path)) and Path(item).is_absolute():
                continue
            result[key] = _selection_identity(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_selection_identity(item) for item in value]
    if isinstance(value, Path) or (isinstance(value, str) and Path(value).is_absolute()):
        raise ArtifactError("selected report identity must use content identities rather than absolute project paths")
    return value


def _check_compatibility(definition, runs, profile_id, output_kinds):
    from ovlab_report_sdk.plugin import ReportModuleCompatibilityError
    if profile_id not in {profile.profile_id for profile in definition.profiles}:
        raise ReportModuleCompatibilityError(f"report does not declare profile: {profile_id}")
    unknown = set(output_kinds) - set(definition.output_kinds)
    if unknown:
        raise ReportModuleCompatibilityError(f"report does not support output kinds: {sorted(unknown)}")
    for run in runs:
        if run.category not in definition.run_categories or run.schema_version not in definition.canonical_schemas:
            raise ReportModuleCompatibilityError(
                f"report does not support canonical input {run.category}:{run.run_id} ({run.schema_version})")
        for requirement in definition.metric_requirements:
            for scope in requirement.scopes:
                rows = [row for row in run.metric_results if row.get("metric_id") == requirement.metric_id
                        and row.get("scope") == scope]
                compatible = [row for row in rows
                              if row.get("method_version", row.get("metric_version")) in requirement.method_versions
                              and row.get("unit") == requirement.unit]
                if requirement.required and (not compatible or len(compatible) != len(rows)):
                    raise ReportModuleCompatibilityError(
                        f"report requires {requirement.metric_id} methods {requirement.method_versions} "
                        f"unit {requirement.unit!r} scope {scope} in {run.category}:{run.run_id}; "
                        "recorded results are missing or incompatible")


def _atomic_json(path, value):
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as stream:
            stream.write(canonical_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ReportPublisher:
    def __init__(self, output_root: str | Path | None = None, *, max_files: int = 10_000,
                 max_total_bytes: int = 2 * 1024 ** 3,
                 max_source_files: int = MAX_FILES, max_source_bytes: int = MAX_TOTAL_BYTES):
        for name, value in (("max_files", max_files), ("max_total_bytes", max_total_bytes),
                            ("max_source_files", max_source_files), ("max_source_bytes", max_source_bytes)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.output_root = Path(output_root).expanduser().resolve() if output_root is not None else None
        self.max_files = max_files
        self.max_total_bytes = max_total_bytes
        self.max_source_files = max_source_files
        self.max_source_bytes = max_source_bytes

    def publish(self, module, request, *, selection: Mapping,
                output_root: str | Path | None = None, target_namespace: str = "reports",
                context: Mapping | None = None) -> dict:
        """Render a module request, seal its inventory and publish an immutable build.

        ``request`` may be a ReportRequest or its keyword mapping without staging.
        ``selection`` is the selected portable source/artifact/dependency/image lock.
        Its complete JSON identity is recorded; operational absolute location fields
        are excluded so relocating unchanged acquired source does not change a build.
        """
        from ovlab_report_sdk.runtime import ReportOutput, ReportRequest
        if not isinstance(selection, Mapping) or not selection:
            raise ArtifactError("report publication requires a selected module execution identity")
        if isinstance(request, ReportRequest):
            args = {"runs": request.runs, "profile_id": request.profile_id,
                    "config": request.config, "output_kinds": request.output_kinds}
            if hasattr(request, "context"):
                args["context"] = request.context
        elif isinstance(request, Mapping):
            args = dict(request)
            args.pop("staging", None)
        else:
            raise ArtifactError("report publication requires a ReportRequest or request mapping")
        if context is not None:
            if not isinstance(context, Mapping):
                raise ArtifactError("report context must be a mapping")
            args["context"] = context
        context_snapshot = plain(args.get("context", {}))
        canonical_bytes(context_snapshot)
        root = Path(output_root).expanduser().resolve() if output_root is not None else self.output_root
        if root is None:
            raise ArtifactError("report publication requires output_root")
        namespace = root / relative_path(target_namespace)
        resolved_namespace = namespace.resolve()
        if not resolved_namespace.is_relative_to(root):
            raise ArtifactError("report target namespace escapes output_root")
        if any(path.is_symlink() for path in [namespace, *namespace.parents] if path.is_relative_to(root)):
            raise ArtifactError("report target namespace contains a symlink")
        # Check the whole staging parent before creating any directory.
        for run in args.get("runs", ()):
            if resolved_namespace.is_relative_to(run.root) or run.root.is_relative_to(resolved_namespace):
                raise ArtifactError("report output must be separate from canonical inputs")
        missing = []
        parent = namespace
        while not parent.exists() and parent.is_relative_to(root):
            missing.append(parent)
            parent = parent.parent
        namespace.mkdir(parents=True, exist_ok=True)
        # Keep host and isolated worker access compatible independently of the
        # caller's umask. Never chmod existing bind roots or previous builds.
        for parent in reversed(missing):
            parent.chmod(0o2770)
        lock_path = namespace / ".publish.lock"
        if lock_path.is_symlink():
            raise ArtifactError("report publication lock must not be a symlink")
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stage = Path(tempfile.mkdtemp(prefix=".report-", suffix=".partial", dir=namespace))
            published = None
            try:
                args["staging"] = stage
                config = args.get("config", {})
                args["config"] = module.normalize_config(config, "report.config")
                prepared = ReportRequest(**args)
                definition = module.describe()
                _check_compatibility(definition, prepared.runs, prepared.profile_id, prepared.output_kinds)
                resolve = getattr(module, "resolve_render_config", None)
                if resolve is not None:
                    effective = resolve(prepared)
                    if effective is not prepared.config:
                        prepared = replace(prepared, config=module.normalize_config(effective, "report.config"))
                sources, source_count, source_bytes = [], 0, 0
                for run in prepared.runs:
                    actual = (open_training_run(run.root) if run.category == "train"
                              else open_evaluation_run(run.root, allow_partial=True))
                    if (actual.run_id != run.run_id or actual.schema_version != run.schema_version
                            or canonical_bytes(actual.manifest) != canonical_bytes(run.manifest)
                            or canonical_bytes(actual.metric_results) != canonical_bytes(run.metric_results)):
                        raise ArtifactError("canonical view differs from its recorded manifest or metric results")
                    rows = canonical_inputs(run.root, max_files=self.max_source_files,
                                            max_total_bytes=self.max_source_bytes)
                    source_count += len(rows)
                    source_bytes += sum(row["size_bytes"] for row in rows)
                    if source_count > self.max_source_files or source_bytes > self.max_source_bytes:
                        raise ArtifactError("canonical inputs exceed configured aggregate file or byte limits")
                    # Staging and final build are siblings: links produced while
                    # rendering have the same depth after the atomic rename.
                    sources.append({"category": run.category, "run_id": run.run_id,
                                    "schema_version": run.schema_version,
                                    "source_root": Path(os.path.relpath(run.root, stage)).as_posix(),
                                    "files": list(rows)})
                identity = {
                    "publisher_contract": PUBLISHER_CONTRACT, "sdk_contract": SDK_CONTRACT,
                    "selection": _selection_identity(selection), "report_id": definition.report_id,
                    "profile_id": prepared.profile_id, "config": plain(prepared.config),
                    "output_kinds": list(prepared.output_kinds),
                    "assets": [{"path": asset.path, "sha256": asset.sha256} for asset in definition.assets],
                    "canonical_sources": sources, "context_sha256": digest(context_snapshot),
                }
                build_id = digest(identity)[:24]
                target = namespace / build_id
                source_roots = {(run.category, run.run_id): run.root for run in prepared.runs}
                if target.exists():
                    if target.is_symlink():
                        raise ArtifactError("report build target must not be a symlink")
                    verified = verify_report_bundle(target, source_roots=source_roots,
                                                    max_files=self.max_files, max_total_bytes=self.max_total_bytes,
                                                    max_source_files=self.max_source_files, max_source_bytes=self.max_source_bytes)
                    _atomic_json(namespace / "latest.json", {"schema_version": BUNDLE_SCHEMA, "build_id": build_id})
                    return {**verified, "reused": True}
                try:
                    output = module.render(prepared)
                except Exception as exc:
                    raise ReportingRendererError(f"selected report module render failed: {exc}") from exc
                if stage.is_symlink() or not stage.is_dir():
                    raise ArtifactError("report module replaced its core-created staging directory")
                if not isinstance(output, ReportOutput):
                    raise ArtifactError("report module must return an SDK ReportOutput")
                output.validate_files(stage)
                if any(item.path in {"manifest.json", "latest.json"} for item in output.files):
                    raise ArtifactError("report module may not write publication manifests or latest pointers")
                rows = file_inventory(stage, max_files=self.max_files, max_total_bytes=self.max_total_bytes,
                                      allow_hardlinks=False)
                declared = {item.path: item.media_type for item in output.files}
                if (len(prepared.output_kinds) == 1
                        and prepared.output_kinds[0] in {"html", "isolated", "grouped", "overview"}
                        and "index.html" not in declared):
                    raise ArtifactError("browser report jobs must declare an index.html entrypoint")
                if set(declared) != {row["path"] for row in rows}:
                    raise ArtifactError("report output contains missing or unlisted files")
                for run, source in zip(prepared.runs, sources, strict=True):
                    verify_inventory(run.root, source["files"], exact=True,
                                     max_files=self.max_source_files, max_total_bytes=self.max_source_bytes)
                rows = [{**row, "media_type": declared[row["path"]]} for row in rows]
                manifest = {"schema_version": BUNDLE_SCHEMA, "build_id": build_id,
                            "identity_inputs": identity, "context": context_snapshot, "files": rows}
                manifest["manifest_payload_sha256"] = digest(manifest)
                (stage / "manifest.json").write_bytes(canonical_bytes(manifest))
                # Seal only files created by this publisher; prior builds stay intact.
                for path in stage.rglob("*"):
                    path.chmod(0o2775 if path.is_dir() else 0o664)
                stage.chmod(0o2775)
                stage.rename(target)
                published = target
                verified = verify_report_bundle(target, source_roots=source_roots,
                                                max_files=self.max_files, max_total_bytes=self.max_total_bytes,
                                                max_source_files=self.max_source_files, max_source_bytes=self.max_source_bytes)
                _atomic_json(namespace / "latest.json", {"schema_version": BUNDLE_SCHEMA, "build_id": build_id})
                published = None
                return {**verified, "reused": False}
            except Exception:
                if published is not None:
                    shutil.rmtree(published, ignore_errors=True)
                raise
            finally:
                if stage.is_symlink() or (stage.exists() and not stage.is_dir()):
                    stage.unlink(missing_ok=True)
                else:
                    shutil.rmtree(stage, ignore_errors=True)

