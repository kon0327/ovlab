"""Renderer-free verification of recorded report and export artifacts.

Verification uses stored inventories and canonical evidence only. It deliberately
does not import provider loading, profiles, assets or presentation/model builders.
Exact re-rendering is a separate operation requiring the recorded execution lock.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from .canonical_readers import (
    MAX_FILES, MAX_TOTAL_BYTES, bounded_file, digest, read_json, sha256,
    verify_evaluation_run, verify_inventory, verify_training_run,
)
from .errors import ArtifactError

BUNDLE_SCHEMA = "ovlab.report-bundle/v1"
HISTORICAL_SCHEMAS = frozenset({
    "ovlab.report-manifest/v1", "ovlab.training-performance-report-manifest/v1",
    "ovlab.interactive-report/v1", "ovlab.export-metadata/v2", "ovlab.training-export/v1",
})
_TRAINING_INPUTS = {
    "training_manifest_sha256": "manifest.json", "metrics_sha256": "metrics.jsonl",
    "result_sha256": "result.json", "plan_sha256": "training-plan.json",
    "data_flow_sha256": "data-flow.json",
}


def _payload(manifest):
    payload = dict(manifest)
    recorded = payload.pop("manifest_payload_sha256", None)
    if recorded != digest(payload):
        raise ArtifactError("report manifest payload checksum mismatch")


def _source_link(target, value):
    if (not isinstance(value, str) or not value or PurePosixPath(value).is_absolute()
            or "\\" in value or ":" in value or any(ord(char) < 32 for char in value)
            or str(PurePosixPath(value)) != value):
        raise ArtifactError("canonical source root must be a normalized relative link")
    path = target / value
    # A root link may traverse parents, while canonical files stay bounded below
    # that exact root. Reject symlink components even if they resolve in bounds.
    current = target
    for component in PurePosixPath(value).parts:
        current /= component
        if current.is_symlink():
            raise ArtifactError("canonical source root contains a symlink")
    if not path.is_dir():
        raise ArtifactError("recorded canonical source root is unavailable")
    return path.resolve()


def _lookup_source(source_roots, run_id=None, category=None):
    if not isinstance(source_roots, Mapping) or not source_roots:
        raise ArtifactError("historical verification requires explicit canonical source_roots")
    keys = ((category, run_id), f"{category}:{run_id}", run_id)
    for key in keys:
        if key in source_roots:
            return Path(source_roots[key]).resolve()
    if len(source_roots) == 1 and run_id is None:
        return Path(next(iter(source_roots.values()))).resolve()
    raise ArtifactError(f"canonical source root is unavailable for {category or 'run'}:{run_id}")


def _verify_source(root, category):
    if category == "train":
        return verify_training_run(root)
    if category == "evaluate":
        return verify_evaluation_run(root, allow_partial=True)
    raise ArtifactError("recorded canonical source category is unsupported")


def verify_report_bundle(target: str | Path, *, source_roots: Mapping | None = None,
                         max_files: int = MAX_FILES, max_total_bytes: int = MAX_TOTAL_BYTES,
                         max_source_files: int = MAX_FILES, max_source_bytes: int = MAX_TOTAL_BYTES) -> dict:
    target = Path(target).resolve()
    manifest = read_json(bounded_file(target, "manifest.json"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA:
        raise ArtifactError("unsupported report bundle schema")
    _payload(manifest)
    identity = manifest.get("identity_inputs")
    if not isinstance(identity, dict) or digest(identity)[:24] != manifest.get("build_id") or manifest.get("build_id") != target.name:
        raise ArtifactError("report bundle build identity mismatch")
    context = manifest.get("context", {})
    if digest(context) != identity.get("context_sha256"):
        raise ArtifactError("report context checksum mismatch")
    sources = identity.get("canonical_sources")
    if not isinstance(sources, list) or len(sources) > max_source_files:
        raise ArtifactError("report canonical source inventory is invalid")
    seen, source_count, source_bytes = set(), 0, 0
    for source in sources:
        if not isinstance(source, dict):
            raise ArtifactError("report canonical source entry is invalid")
        key = (source.get("category"), source.get("run_id"))
        if key in seen or not all(isinstance(item, str) and item for item in key):
            raise ArtifactError("report canonical source identities are invalid or duplicated")
        seen.add(key)
        root = _source_link(target, source.get("source_root"))
        if source_roots is not None and _lookup_source(source_roots, key[1], key[0]) != root:
            raise ArtifactError("recorded canonical source root is outside configured source_roots")
        actual_manifest = _verify_source(root, key[0])
        if actual_manifest.get("run_id", root.name) != key[1]:
            raise ArtifactError("report canonical run identity mismatch")
        source_files = verify_inventory(root, source.get("files"), exact=True,
                                        max_files=max_source_files, max_total_bytes=max_source_bytes)
        source_count += len(source_files)
        source_bytes += sum(row["size_bytes"] for row in source_files)
        if source_count > max_source_files or source_bytes > max_source_bytes:
            raise ArtifactError("report canonical sources exceed configured aggregate file or byte limits")
    files = verify_inventory(target, manifest.get("files"), exact=True, exclude=("manifest.json",),
                             max_files=max_files, max_total_bytes=max_total_bytes)
    return {
        "schema_version": BUNDLE_SCHEMA, "build_id": manifest["build_id"],
        "derived_build_id": manifest["build_id"], "integrity": "verified",
        "output": str(target), "verified_file_count": len(files),
        "canonical_run_modified": False,
    }


def _training_inputs(root, source):
    if not isinstance(source, Mapping) or not source or set(source) - set(_TRAINING_INPUTS):
        raise ArtifactError("historical training source checksums are invalid")
    verify_training_run(root)
    for key, checksum in source.items():
        if checksum is None and key == "data_flow_sha256":
            if (root / "data-flow.json").exists():
                raise ArtifactError("canonical training report inputs changed")
            continue
        if sha256(bounded_file(root, _TRAINING_INPUTS[key])) != checksum:
            raise ArtifactError(f"canonical training report input checksum mismatch: {key}")


def _identity_sources(identity, *, source_roots, run_id=None):
    if not isinstance(identity, Mapping):
        raise ArtifactError("historical report source identity is invalid")
    if "source_identity" in identity:
        return _identity_sources(identity["source_identity"], source_roots=source_roots, run_id=run_id)
    if "source" in identity and isinstance(identity["source"], Mapping):
        root = _lookup_source(source_roots, run_id, "train")
        _training_inputs(root, identity["source"])
        return
    inputs = identity.get("canonical_inputs")
    if isinstance(inputs, list):
        root = _lookup_source(source_roots, run_id, "evaluate")
        verify_evaluation_run(root, allow_partial=True)
        verify_inventory(root, inputs)
    elif isinstance(inputs, Mapping):
        root = _lookup_source(source_roots, run_id, "train")
        _training_inputs(root, inputs)
    else:
        raise ArtifactError("historical report has no supported recorded canonical source inventory")


def verify_historical_report(target: str | Path, *, source_roots: Mapping,
                             max_files: int = MAX_FILES, max_total_bytes: int = MAX_TOTAL_BYTES) -> dict:
    """Verify known historical bytes without the original method/renderer code."""
    target = Path(target).resolve()
    filename = "manifest.json" if (target / "manifest.json").is_file() else "metadata.json"
    manifest = read_json(bounded_file(target, filename))
    schema = manifest.get("schema_version")
    if schema not in HISTORICAL_SCHEMAS:
        raise ArtifactError("unsupported historical report/export schema")
    if filename == "manifest.json":
        _payload(manifest)
        identity = manifest.get("identity_inputs")
        build_id = manifest.get("build_id", manifest.get("derived_build_id"))
        if build_id != target.name or digest(identity)[:20] != build_id:
            raise ArtifactError("historical report build identity mismatch")
        run_id = manifest.get("run_id", manifest.get("training_run_id"))
        if run_id is None and (target / "model.json").is_file():
            model = read_json(bounded_file(target, "model.json"))
            run_id = model.get("training_run_id", model.get("run", {}).get("run_id"))
            if "model_sha256" in identity and digest(model) != identity["model_sha256"]:
                raise ArtifactError("historical interactive model identity mismatch")
        _identity_sources(identity, source_roots=source_roots, run_id=run_id)
    elif schema == "ovlab.training-export/v1":
        sources = manifest.get("source_integrity")
        if not isinstance(sources, Mapping) or not sources:
            raise ArtifactError("historical training export source inventory is invalid")
        for run_id, checksum in sources.items():
            root = _lookup_source(source_roots, run_id, "train")
            verify_training_run(root)
            if sha256(bounded_file(root, "manifest.json")) != checksum:
                raise ArtifactError(f"training export canonical source changed: {run_id}")
    else:
        source = manifest.get("source", {})
        if not isinstance(source, Mapping) or manifest.get("export_type") not in {"isolated", "grouped"}:
            raise ArtifactError("historical export source inventory is invalid")
        sources = ({source.get("run"): source.get("canonical_integrity_sha256")}
                   if manifest["export_type"] == "isolated" else source.get("canonical_integrity"))
        if not isinstance(sources, Mapping) or not sources:
            raise ArtifactError("historical export source inventory is invalid")
        if manifest["export_type"] == "grouped" and set(source.get("runs", [])) != set(sources):
            raise ArtifactError("historical export source identities disagree")
        for run_id, checksum in sources.items():
            root = _lookup_source(source_roots, run_id, "evaluate")
            verify_evaluation_run(root)
            if sha256(bounded_file(root, "integrity.json")) != checksum:
                raise ArtifactError(f"evaluation export canonical source changed: {run_id}")
    files = verify_inventory(target, manifest.get("files"), exact=True, exclude=(filename,),
                             max_files=max_files, max_total_bytes=max_total_bytes)
    return {"schema_version": schema, "integrity": "verified", "output": str(target),
            "verified_file_count": len(files), "canonical_run_modified": False,
            "provenance": "historical-recorded-artifact", "exact_rerender_verified": False}


def verify_report(target: str | Path, *, source_roots: Mapping | None = None, **limits) -> dict:
    target = Path(target).resolve()
    if (target / "manifest.json").is_file() and read_json(target / "manifest.json").get("schema_version") == BUNDLE_SCHEMA:
        return verify_report_bundle(target, source_roots=source_roots, **limits)
    return verify_historical_report(target, source_roots=source_roots, **limits)
