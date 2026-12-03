"""Host preparation and immutable replay identities for selected metric modules.

This module is standard-library-only. Planning reads selected controls but
never acquires sources, creates artifacts or invokes Docker. Actual preparation
publishes durable artifacts and purpose-specific execution images.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError

METRIC_EXECUTION_SCHEMA = "ovlab.metric-execution/v1"
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ARTIFACT = re.compile(r"module-[0-9a-f]{64}\Z")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def metric_selection_for_experiment(repository_root, experiment, *, builder=None, catalog=None):
    """Resolve the selected metric controls without a local/runtime profile."""
    if builder is None:
        from .config_bundle import ConfigBundleBuilder
        builder = ConfigBundleBuilder(repository_root)
    from .metric_selection import resolve_metric_selection
    document = builder.load_component(str(experiment).removeprefix("configs/"), "experiment")
    metrics = builder.load_component(document["components"]["metrics"], "metric_set")
    return resolve_metric_selection(metrics, repository_root, catalog=catalog)


def metric_execution_plan(selection, *, benchmark_image, reporting_image):
    """Describe role selection without writing files or resolving Docker tags."""
    return {"schema_version": METRIC_EXECUTION_SCHEMA, "module_hash": selection.module_hash,
            "providers": sorted(set(selection.providers.values())),
            "evaluation": {"base_image": benchmark_image, "purpose": "evaluation"},
            "recompute": {"base_image": reporting_image, "purpose": "recompute"},
            "side_effects_performed": False}


def verify_metric_selection_bundle(bundle, selection):
    """Reject source-provenance changes between config freeze and role builds."""
    try:
        frozen = json.loads(dict(bundle.overlays)["extensions/lock.json"])["lock"]
        providers = {reference: frozen["providers"][reference] for reference in sorted(set(selection.providers.values()))}
        projects = {reference.split(":", 2)[-1].split("/", 1)[0] for reference in providers}
        sources = {source for descriptor in providers.values() for source in descriptor["sources"]}
        expected = {"schema_version": frozen["schema_version"], "providers": providers, "builds": {},
                    "projects": {name: frozen["projects"][name] for name in sorted(projects)},
                    "sources": {name: frozen["sources"][name] for name in sorted(sources)}}
    except (ValueError, TypeError, KeyError) as exc:
        raise ConfigCompatibilityError("configuration bundle has no complete selected metric lock") from exc
    if expected != _plain(selection.selected_lock):
        raise ConfigCompatibilityError("metric module selection changed after configuration bundling; resolve the experiment again")


def module_store_root(repository_root, *, environment=None, runs_root=None):
    values = os.environ if environment is None else environment
    configured = values.get("OVLAB_MODULE_STORE")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else Path(repository_root) / path
    if runs_root is not None:
        return Path(runs_root).parent / "modules"
    data = Path(values.get("OVLAB_DATA_ROOT") or Path(repository_root).parent / "ovlab-data")
    return data / "modules"


def _inspect_image(reference, runner, *, required=False):
    from .execution_artifacts import from_environment
    artifacts = from_environment()
    if artifacts is not None:
        # Missing/tampered prepared artifacts never fall back to Docker or a pull.
        return artifacts.inspect(reference)
    result = runner(["docker", "image", "inspect", "--format", "{{json .}}", reference],
                    text=True, capture_output=True, check=False)
    if result.returncode:
        if required:
            raise ConfigReferenceError(f"required module execution image is unavailable locally: {reference}; rebuild/acquire it explicitly")
        return None
    try:
        row = json.loads(result.stdout)
        if not isinstance(row, dict) or not isinstance(row.get("Config", {}), dict):
            raise ValueError("invalid image metadata")
        image_id = row["Id"]
        labels = row.get("Config", {}).get("Labels") or {}
        if not isinstance(image_id, str) or not _IMAGE.fullmatch(image_id) or not isinstance(labels, dict):
            raise ValueError("invalid image identity")
    except (ValueError, TypeError, KeyError) as exc:
        raise ConfigCompatibilityError(f"cannot inspect immutable module execution image: {reference}") from exc
    return {"id": image_id, "labels": labels}


def _ensure_image(artifact, base_image, runner, *, offline, image_namespace="ovlab-metric-execution"):
    from .module_build import build_module_image
    base = _inspect_image(base_image, runner, required=True)
    original = base["labels"].get("io.github.ovlab.module-base.image")
    if original is not None:
        if not isinstance(original, str) or not _IMAGE.fullmatch(original):
            raise ConfigCompatibilityError("selected module image has an invalid original base identity")
        # A prebuilt metric image is not a new base onto which the same module
        # should be installed twice. Its immutable original base remains local.
        base_image = original
        _inspect_image(base_image, runner, required=True)
    preview = build_module_image(artifact.path, base_image=base_image, image=f"{image_namespace}:plan",
                                 offline=offline, dry_run=True, runner=runner)
    tag = f"{image_namespace}:{artifact.purpose}-{preview['build_sha256']}"
    expected = {"io.github.ovlab.module-artifact.sha256": artifact.sha256,
                "io.github.ovlab.module-build.sha256": preview["build_sha256"],
                "io.github.ovlab.module-purpose": artifact.purpose,
                "io.github.ovlab.module-base.image": preview["base_image_id"]}
    selected = base if all(base["labels"].get(key) == value for key, value in expected.items()) else _inspect_image(tag, runner)
    if selected is None:
        build_module_image(artifact.path, base_image=base_image, image=tag, offline=offline, runner=runner)
        selected = _inspect_image(tag, runner, required=True)
    if any(selected["labels"].get(key) != value for key, value in expected.items()):
        raise ConfigCompatibilityError(f"module execution image {tag} differs from its selected artifact/build; remove the conflicting tag and rebuild")
    return {"artifact_id": artifact.artifact_id, "artifact_sha256": artifact.sha256,
            "image_id": selected["id"], "image": tag, "base_image_id": preview["base_image_id"],
            "build_sha256": preview["build_sha256"]}


def validate_metric_execution(document):
    """Validate the portable execution record shared by deployment and workers."""
    required = {"schema_version", "module_hash", "evaluation", "recompute"}
    if (not isinstance(document, Mapping) or set(document) != required
            or document.get("schema_version") != METRIC_EXECUTION_SCHEMA
            or not isinstance(document.get("module_hash"), str) or not _SHA.fullmatch(document["module_hash"])):
        raise ConfigSchemaError("invalid recorded metric execution identity")
    fields = {"artifact_id", "artifact_sha256", "image_id", "image", "base_image_id", "build_sha256"}
    for purpose in ("evaluation", "recompute"):
        row = document[purpose]
        if (not isinstance(row, Mapping) or set(row) != fields
                or not isinstance(row.get("artifact_id"), str) or not _ARTIFACT.fullmatch(row["artifact_id"])
                or row.get("artifact_sha256") != row["artifact_id"].removeprefix("module-")
                or not isinstance(row.get("image_id"), str) or not _IMAGE.fullmatch(row["image_id"])
                or not isinstance(row.get("base_image_id"), str) or not _IMAGE.fullmatch(row["base_image_id"])
                or not isinstance(row.get("build_sha256"), str) or not _SHA.fullmatch(row["build_sha256"])
                or row.get("image") != f"ovlab-metric-execution:{purpose}-{row['build_sha256']}"):
            raise ConfigSchemaError(f"invalid recorded metric {purpose} execution identity")
    return _plain(document)


def prepare_metric_execution(repository_root, selection, *, benchmark_image, reporting_image,
                             store_root, offline=False, runner=subprocess.run, catalog=None):
    """Freeze exact code and configs; reuse/build only the two selected roles."""
    from .extensions import ExtensionCatalog
    from .module_artifacts import freeze_module_artifact
    if catalog is None:
        from .policy_plugins import registry_path
        catalog = ExtensionCatalog(repository_root, registry_path=registry_path(repository_root), offline=offline)
    store = Path(store_root)
    configs = selection.normalized_config_documents()
    execution = {"schema_version": METRIC_EXECUTION_SCHEMA, "module_hash": selection.module_hash}
    for purpose, base_image in (("evaluation", benchmark_image), ("recompute", reporting_image)):
        artifact = freeze_module_artifact(catalog, tuple(selection.providers.values()), store / "artifacts",
                                          purpose=purpose, configs=configs, acquire=not offline)
        if artifact.manifest["lock"] != _plain(selection.selected_lock):
            raise ConfigCompatibilityError("metric module sources changed after configuration resolution; resolve the experiment again")
        execution[purpose] = _ensure_image(artifact, base_image, runner, offline=offline)
    execution = validate_metric_execution(execution)
    receipt_id = hashlib.sha256(_canonical(execution)).hexdigest()
    receipts = store / "executions"
    if receipts.is_symlink():
        raise ConfigReferenceError("module execution receipt directory cannot be a symlink")
    receipts.mkdir(parents=True, exist_ok=True)
    target = receipts / f"{receipt_id}.json"
    if target.is_symlink():
        raise ConfigReferenceError("module execution receipt cannot be a symlink")
    with tempfile.NamedTemporaryFile(prefix=".execution-", dir=receipts, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_canonical(execution) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.chmod(0o444)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return execution


def recorded_recompute_image(runs_root, reference, *, runner=subprocess.run):
    """Select a run's exact local recompute image before isolated CLI execution."""
    from .run_references import resolve_run_reference_tree
    resolved = resolve_run_reference_tree(runs_root, reference, category="evaluate", label="evaluation run")
    plan_path, integrity_path = resolved.path / "plan.json", resolved.path / "integrity.json"
    if plan_path.is_symlink() or integrity_path.is_symlink():
        raise ConfigReferenceError("canonical metric execution metadata cannot be a symlink")
    try:
        payload = plan_path.read_bytes()
        integrity = json.loads(integrity_path.read_text())
        if (not isinstance(integrity, dict) or integrity.get("algorithm") != "sha256"
                or not isinstance(integrity.get("files"), list)
                or any(not isinstance(row, dict) for row in integrity["files"])):
            raise ValueError("invalid canonical integrity inventory")
        rows = [row for row in integrity["files"] if row.get("path") == "plan.json"]
        if (len(rows) != 1 or rows[0].get("sha256") != hashlib.sha256(payload).hexdigest()
                or rows[0].get("size_bytes") != len(payload)):
            raise ValueError("plan checksum mismatch")
        plan = json.loads(payload)
        if not isinstance(plan, dict) or not isinstance(plan.get("metadata", {}), dict):
            raise ValueError("invalid canonical plan metadata")
        metadata = plan.get("metadata", {})
        document = metadata.get("metric_execution")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ConfigCompatibilityError("cannot verify the canonical metric execution plan") from exc
    if document is None:
        raise ConfigCompatibilityError("this historical run has no locked metric execution image; exact module recomputation is unavailable")
    execution = validate_metric_execution(document)
    if metadata.get("metric_module_hash") != execution["module_hash"]:
        raise ConfigCompatibilityError("recorded metric execution differs from its scientific module selection")
    row = execution["recompute"]
    image = _inspect_image(row["image_id"], runner, required=True)
    if image["labels"].get("io.github.ovlab.deployment.contract") != "canonical-readonly-reporting-v2":
        raise ConfigCompatibilityError("recorded recompute image needs rebuilding with the supported canonical-readonly reporting contract")
    expected = {"io.github.ovlab.module-artifact.sha256": row["artifact_sha256"],
                "io.github.ovlab.module-build.sha256": row["build_sha256"],
                "io.github.ovlab.module-purpose": "recompute",
                "io.github.ovlab.module-base.image": row["base_image_id"]}
    if image["id"] != row["image_id"] or any(image["labels"].get(key) != value for key, value in expected.items()):
        raise ConfigCompatibilityError("recorded recompute image does not contain its exact selected metric artifact")
    return row["image_id"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Select the canonical run's exact recompute image")
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("reference")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(recorded_recompute_image(args.runs_root, args.reference))
    except (ValueError, RuntimeError) as exc:
        from .cli import _classify, _json_output
        code, category = _classify(exc)
        if args.json:
            _json_output("report recompute", "error", None, ({"code": category,
                "type": type(exc).__name__, "message": str(exc), "context": {}},))
        print(f"ovlab: metric replay: {exc}", file=sys.stderr)
        return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
