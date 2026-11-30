"""Verified report control loading, without concrete presentation dependencies."""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ConfigCompatibilityError, ConfigSchemaError
from .extensions import ExtensionCatalog
from .module_catalog import load_module
from .policy_plugins import registry_path
from .report_settings import ReportSelection, canonical, plain

_IMAGE_METADATA = Path("/usr/share/ovlab/module-image.json")


def _verify_image(artifact, selection, execution):
    from .report_execution import validate_report_execution
    checked = validate_report_execution(execution)
    if checked["module_hash"] != selection.module_hash:
        raise ConfigCompatibilityError("report execution differs from its selected module controls")
    row = checked["report"]
    if artifact.purpose != "report" or artifact.artifact_id != row["artifact_id"]:
        raise ConfigCompatibilityError("report worker artifact differs from its recorded execution identity")
    expected = {"artifact_id": row["artifact_id"], "artifact_sha256": row["artifact_sha256"],
                "base_image_id": row["base_image_id"], "build_sha256": row["build_sha256"], "purpose": "report"}
    try:
        image = json.loads(_IMAGE_METADATA.read_text())
        if not isinstance(image, dict) or any(image.get(key) != value for key, value in expected.items()):
            raise ValueError("worker image differs from its recorded build")
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigCompatibilityError("report worker image provenance differs from its recorded execution identity") from exc


def selected_report_module(selection, repository_root, *, environment, execution=None):
    """Verify selected sources/config/image before importing the module control."""
    if not isinstance(selection, ReportSelection):
        raise ConfigSchemaError("report runtime requires a resolved ReportSelection")
    artifact_path = environment.get("OVLAB_MODULE_ARTIFACT_ROOT")
    if artifact_path:
        from .module_artifacts import artifact_catalog, verify_module_artifact
        artifact = verify_module_artifact(artifact_path)
        if execution is None:
            raise ConfigCompatibilityError("frozen report execution requires its exact recorded image/artifact identity")
        _verify_image(artifact, selection, execution)
        if (canonical(artifact.manifest["lock"]) != canonical(selection.selected_lock)
                or canonical(artifact.manifest["configs"]) != canonical(selection.normalized_config_documents())):
            raise ConfigCompatibilityError("report artifact code/config closure differs from its selected lock")
        catalog = artifact_catalog(artifact)
    else:
        if execution is not None or (Path(repository_root) / "configs/.ovlab-bundle.json").is_file():
            raise ConfigCompatibilityError("frozen report execution requires its exact composed module artifact")
        from .report_selection import selected_report_lock
        catalog = ExtensionCatalog(repository_root, environment=environment)
        if canonical(selected_report_lock(catalog, selection.provider)) != canonical(selection.selected_lock):
            raise ConfigCompatibilityError("report source identity changed after configuration resolution")
    module = load_module(catalog, selection.provider, expected_kind="report")
    if canonical(module.describe()) != canonical(selection.definition):
        raise ConfigCompatibilityError("report runtime control differs from its recorded declaration")
    normalized = module.normalize_config(plain(selection.settings), "recorded report settings")
    if canonical(normalized) != canonical(selection.settings):
        raise ConfigCompatibilityError("report runtime changed its normalized presentation config")
    return module


def selection_from_environment(environment):
    """Read the paired host preparation records supplied to an isolated worker."""
    from .report_execution import validate_report_execution
    selected = environment.get("OVLAB_REPORT_SELECTION")
    execution = environment.get("OVLAB_REPORT_EXECUTION")
    if not selected or not execution:
        raise ConfigCompatibilityError("report worker requires explicit OVLAB_REPORT_SELECTION and OVLAB_REPORT_EXECUTION")
    try:
        selection = ReportSelection.from_document(json.loads(selected))
        recorded = validate_report_execution(json.loads(execution))
    except (ValueError, TypeError) as exc:
        raise ConfigSchemaError("invalid report worker selection/execution environment") from exc
    if recorded["module_hash"] != selection.module_hash:
        raise ConfigCompatibilityError("report worker selection differs from its execution record")
    return selection, recorded


def publication_identity(selection, execution=None):
    """Complete renderer identity for generic cache/publication; never science."""
    identity = selection.document()
    if execution is not None:
        from .report_execution import validate_report_execution
        checked = validate_report_execution(execution)
        if checked["module_hash"] != selection.module_hash:
            raise ConfigCompatibilityError("report publication execution differs from its selected module")
        identity["execution"] = checked
    return identity
