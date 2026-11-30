"""Host-only preparation of the separately selected report execution closure."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .module_execution import _ensure_image, _inspect_image
from .report_settings import canonical, plain

REPORT_EXECUTION_SCHEMA = "ovlab.report-execution/v1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ARTIFACT = re.compile(r"module-[0-9a-f]{64}\Z")


def report_execution_plan(selection, *, reporting_image):
    return {"schema_version": REPORT_EXECUTION_SCHEMA, "module_hash": selection.module_hash,
            "provider": selection.provider, "report": {"base_image": reporting_image, "purpose": "report"},
            "side_effects_performed": False}


def validate_report_capabilities(selection, *, output_kinds, run_categories, canonical_schemas=()):
    """Reject an unsupported production path before image builds or GPU work."""
    requested_kinds, requested_categories = set(output_kinds), set(run_categories)
    unknown_kinds = requested_kinds - set(selection.definition.get("output_kinds", ()))
    unknown_categories = requested_categories - set(selection.definition.get("run_categories", ()))
    if unknown_kinds:
        raise ConfigCompatibilityError(
            f"report provider {selection.provider} does not support required output kinds: {sorted(unknown_kinds)}")
    if unknown_categories:
        raise ConfigCompatibilityError(
            f"report provider {selection.provider} does not support required run categories: {sorted(unknown_categories)}")
    unknown_schemas = set(canonical_schemas) - set(selection.definition.get("canonical_schemas", ()))
    if unknown_schemas:
        raise ConfigCompatibilityError(
            f"report provider {selection.provider} does not support required canonical schemas: {sorted(unknown_schemas)}")


def validate_report_execution(document):
    required = {"schema_version", "module_hash", "report"}
    if (not isinstance(document, Mapping) or set(document) != required
            or document.get("schema_version") != REPORT_EXECUTION_SCHEMA
            or not isinstance(document.get("module_hash"), str) or not _SHA.fullmatch(document["module_hash"])):
        raise ConfigSchemaError("invalid recorded report execution identity")
    row = document["report"]
    fields = {"artifact_id", "artifact_sha256", "image_id", "image", "base_image_id", "build_sha256"}
    if (not isinstance(row, Mapping) or set(row) != fields
            or not isinstance(row.get("artifact_id"), str) or not _ARTIFACT.fullmatch(row["artifact_id"])
            or row.get("artifact_sha256") != row["artifact_id"].removeprefix("module-")
            or not isinstance(row.get("image_id"), str) or not _IMAGE.fullmatch(row["image_id"])
            or not isinstance(row.get("base_image_id"), str) or not _IMAGE.fullmatch(row["base_image_id"])
            or not isinstance(row.get("build_sha256"), str) or not _SHA.fullmatch(row["build_sha256"])
            or row.get("image") != f"ovlab-report-execution:report-{row['build_sha256']}"):
        raise ConfigSchemaError("invalid recorded report worker identity")
    return plain(document)


def _store_receipt(store, execution, selection):
    """Retain authoring controls outside immutable scientific canonical storage."""
    document = {"execution": execution, "selection": selection.document()}
    receipt_id = hashlib.sha256(canonical(document)).hexdigest()
    receipts = Path(store) / "report-executions"
    if any(parent.is_symlink() for parent in (receipts, *receipts.parents)):
        raise ConfigReferenceError("report execution receipt directory cannot contain symlinks")
    receipts.mkdir(parents=True, exist_ok=True)
    target = receipts / f"{receipt_id}.json"
    if target.is_symlink():
        raise ConfigReferenceError("report execution receipt cannot be a symlink")
    with tempfile.NamedTemporaryFile(prefix=".report-execution-", dir=receipts, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical(document) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.chmod(0o444)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_report_execution(repository_root, selection, *, reporting_image, store_root,
                             offline=False, runner=subprocess.run, catalog=None):
    """Freeze and compose only the report project, never model/benchmark/metrics."""
    from .extensions import ExtensionCatalog
    from .module_artifacts import freeze_module_artifact
    from .policy_plugins import registry_path
    catalog = catalog or ExtensionCatalog(repository_root, registry_path=registry_path(repository_root), offline=offline)
    store = Path(store_root)
    artifact = freeze_module_artifact(catalog, [selection.provider], store / "artifacts", purpose="report",
        configs=selection.normalized_config_documents(), acquire=not offline)
    if artifact.manifest["lock"] != plain(selection.selected_lock):
        raise ConfigCompatibilityError("report module sources changed after configuration resolution; resolve the report again")
    execution = {"schema_version": REPORT_EXECUTION_SCHEMA, "module_hash": selection.module_hash,
        "report": _ensure_image(artifact, reporting_image, runner, offline=offline,
                                 image_namespace="ovlab-report-execution")}
    execution = validate_report_execution(execution)
    _store_receipt(store, execution, selection)
    return execution


def recorded_report_image(execution, *, runner=subprocess.run):
    """Choose exact local worker bytes; a current reporting tag is never fallback."""
    checked = validate_report_execution(execution)
    row = checked["report"]
    image = _inspect_image(row["image_id"], runner, required=True)
    expected = {"io.github.ovlab.module-artifact.sha256": row["artifact_sha256"],
                "io.github.ovlab.module-build.sha256": row["build_sha256"],
                "io.github.ovlab.module-purpose": "report",
                "io.github.ovlab.module-base.image": row["base_image_id"]}
    if image["id"] != row["image_id"] or any(image["labels"].get(key) != value for key, value in expected.items()):
        raise ConfigCompatibilityError("recorded report image does not contain its exact selected artifact")
    return row["image_id"]
