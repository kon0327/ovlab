"""Durable selected module sources, configuration and portable execution locks.

Artifacts contain executable source bytes, not only a Git revision. They can be
verified and loaded without the original registry, checkout, Git or network.
Dependency environments belong to the separately recorded composed image.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog, ProviderRef
from .plugin_sources import tree_identity
from .source_checks import excluded_source_path

ARTIFACT_SCHEMA = "ovlab.module-artifact/v1"
MODULE_PURPOSE_KINDS = {"evaluation": "metric", "recompute": "metric", "report": "report", "quantization": "quantization"}
_ID = re.compile(r"module-[0-9a-f]{64}\Z")


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ConfigSchemaError("module artifact configuration must be finite JSON values") from exc


def _json(path):
    def unique(pairs):
        output = {}
        for key, value in pairs:
            if key in output:
                raise ValueError(f"duplicate key: {key}")
            output[key] = value
        return output
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        raise ConfigReferenceError(f"cannot read module artifact document {path}: {exc}") from exc


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value or "\0" in value
            or any(part in {"", ".", ".."} for part in value.split("/"))
            or PurePosixPath(value).is_absolute()):
        raise ConfigReferenceError(f"unsafe module artifact relative path: {value!r}")
    return value


def _bounded(root, relative):
    path = root / _relative(relative)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ConfigReferenceError(f"module artifact path escapes its root: {relative}")
    return path


def _inventory(root):
    """Include every persisted byte and executable bit, including lock files."""
    result = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        names = sorted(files + [name for name in dirs if (Path(directory) / name).is_symlink()])
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if relative == "artifact.json":
                continue
            _relative(relative)
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                _bounded(root, relative)
                if not path.exists():
                    raise ConfigReferenceError(f"module artifact contains a broken symlink: {relative}")
                result[relative] = {"symlink": os.readlink(path)}
            elif stat.S_ISREG(mode):
                result[relative] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "size_bytes": path.stat().st_size, "executable": mode & 0o111}
            else:
                raise ConfigReferenceError(f"module artifact contains an unsupported file: {relative}")
    return result


def _write(root, relative, value):
    path = _bounded(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value) + b"\n")


def _copy_source(source, destination):
    before = tree_identity(source)
    def ignore(directory, names):
        parent = Path(directory).relative_to(source)
        return [name for name in names if excluded_source_path(parent / name)]
    shutil.copytree(source, destination, symlinks=True, ignore=ignore)
    if tree_identity(destination) != before or tree_identity(source) != before:
        raise ConfigCompatibilityError("module source changed while freezing its artifact; retry")


def _store_directory(path):
    path = Path(path).expanduser().absolute()
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ConfigReferenceError("module artifact store cannot contain symlink components")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate_selection(root, manifest, frozen):
    """A content hash authenticates bytes; typed closure checks give them meaning."""
    lock = manifest["lock"]
    fields = {"schema_version", "projects", "providers", "sources", "builds"}
    if (not isinstance(lock, dict) or set(lock) != fields or lock["schema_version"] != "ovlab.extension-lock/v1"
            or any(not isinstance(lock[name], dict) for name in fields - {"schema_version"})
            or not lock["providers"] or lock["builds"]):
        raise ConfigSchemaError("invalid selected module execution lock")
    refs = tuple(ProviderRef.parse(ref) for ref in lock["providers"])
    if any(ref.category != "module" or ref.kind != MODULE_PURPOSE_KINDS[manifest["purpose"]] for ref in refs):
        raise ConfigSchemaError("module artifact provider kind differs from its purpose")
    if {ref.project for ref in refs} != set(lock["projects"]):
        raise ConfigSchemaError("module artifact contains unselected projects")
    packages = manifest["packages"]
    configs = manifest["configs"]
    locations = frozen.get("locations")
    if (not isinstance(packages, dict) or set(packages) != set(lock["projects"])
            or not isinstance(configs, dict) or set(configs) - set(lock["providers"])
            or not isinstance(locations, dict) or set(locations) != {"projects", "sources"}
            or not isinstance(locations["projects"], dict) or set(locations["projects"]) != set(lock["projects"])
            or not isinstance(locations["sources"], dict) or set(locations["sources"]) != set(lock["sources"])):
        raise ConfigSchemaError("module artifact packages, configs or locations differ from its selection")
    for source, location in locations["sources"].items():
        ExtensionCatalog._owned_ref(source, "module artifact source")
        if location != f"sources/{source}" or not _bounded(root, location).is_dir():
            raise ConfigSchemaError("module artifact has an invalid selected source location")
        identity = lock["sources"][source]
        if not isinstance(identity, dict) or identity.get("kind") not in {"local", "git"}:
            raise ConfigSchemaError("module artifact has an invalid source identity")
        if identity["kind"] == "local" and identity != {"kind": "local", **tree_identity(root / location)}:
            raise ConfigCompatibilityError(f"module artifact source differs from its selected identity: {source}")
    for project, package in packages.items():
        if (not isinstance(package, dict) or set(package) != {"path", "requirements"}
                or package["path"] != f"sources/{project}/self"
                or locations["projects"][project] != package["path"]
                or not isinstance(package["requirements"], list)
                or any(not isinstance(value, str) for value in package["requirements"])
                or len(package["requirements"]) != len(set(package["requirements"]))):
            raise ConfigSchemaError("module artifact has invalid package metadata")
        if not _bounded(root, package["path"] + "/pyproject.toml").is_file():
            raise ConfigReferenceError("module artifact package is missing pyproject.toml")
        for relative in package["requirements"]:
            _relative(relative)
            if not _bounded(root, package["path"] + "/" + relative).is_file():
                raise ConfigReferenceError("module artifact dependency lock is missing")
    catalog = ExtensionCatalog(root, registry_path=root / "configs/extensions/registry.json", offline=True)
    if set(catalog.document["projects"]) != set(lock["projects"]):
        raise ConfigSchemaError("module artifact registry contains unselected projects")
    for project in lock["projects"]:
        catalog.project_manifest(project)
    required_sources = set()
    required_locks = {project: set() for project in packages}
    for ref in refs:
        descriptor = catalog.resolve_provider(ref).descriptor
        if descriptor != lock["providers"][str(ref)]:
            raise ConfigCompatibilityError(f"module artifact provider differs from its selected descriptor: {ref}")
        required_sources.update(descriptor["sources"])
        execution = descriptor.get("execution", {})
        if not isinstance(execution, dict) or set(execution) - {"requirements"}:
            raise ConfigSchemaError("module provider execution supports only requirements")
        if "requirements" in execution:
            required_locks[ref.project].add(_relative(execution["requirements"]))
    if set(lock["sources"]) != required_sources:
        raise ConfigSchemaError("module artifact contains unselected sources")
    if any(set(packages[project]["requirements"]) != required_locks[project] for project in packages):
        raise ConfigSchemaError("module artifact dependency locks differ from selected providers")


@dataclass(frozen=True)
class ModuleArtifact:
    path: Path
    artifact_id: str
    _manifest: dict

    @property
    def sha256(self):
        return self.artifact_id.removeprefix("module-")

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    @property
    def purpose(self):
        return self._manifest["purpose"]


def verify_module_artifact(path, *, expected_sha256=None):
    """Verify a complete artifact, rejecting missing, changed or extra files."""
    raw_path = Path(path).expanduser().absolute()
    if raw_path.is_symlink():
        raise ConfigReferenceError("module artifact root cannot be a symlink")
    root = raw_path.resolve()
    if (root / "artifact.json").is_symlink():
        raise ConfigReferenceError("module artifact manifest cannot be a symlink")
    manifest = _json(root / "artifact.json")
    fields = {"schema_version", "artifact_id", "purpose", "selection_sha256", "lock", "configs", "packages", "files"}
    if (not isinstance(manifest, dict) or set(manifest) != fields
            or manifest.get("schema_version") != ARTIFACT_SCHEMA
            or manifest.get("purpose") not in MODULE_PURPOSE_KINDS
            or not isinstance(manifest.get("artifact_id"), str)
            or not _ID.fullmatch(manifest["artifact_id"])):
        raise ConfigSchemaError("invalid module artifact manifest")
    payload = {key: value for key, value in manifest.items() if key != "artifact_id"}
    digest = hashlib.sha256(_canonical(payload)).hexdigest()
    if manifest["artifact_id"] != f"module-{digest}" or (expected_sha256 is not None and digest != expected_sha256):
        raise ConfigCompatibilityError("module artifact identity mismatch")
    if manifest["files"] != _inventory(root):
        raise ConfigCompatibilityError("module artifact contents changed or are incomplete")
    lock_document = _json(root / "configs/extensions/lock.json")
    if not isinstance(lock_document, dict) or lock_document.get("lock") != manifest["lock"] or hashlib.sha256(_canonical(manifest["lock"])).hexdigest() != manifest["selection_sha256"]:
        raise ConfigCompatibilityError("module artifact selected lock mismatch")
    _validate_selection(root, manifest, lock_document)
    return ModuleArtifact(root, manifest["artifact_id"], manifest)


def artifact_catalog(artifact):
    """Return a frozen catalog backed exclusively by verified artifact bytes."""
    checked = verify_module_artifact(artifact.path if isinstance(artifact, ModuleArtifact) else artifact)
    return ExtensionCatalog(checked.path, registry_path=checked.path / "configs/extensions/registry.json", offline=True)


def freeze_module_artifact(catalog, provider_refs, store_root, *, purpose="evaluation", configs=None, acquire=False):
    """Freeze only explicitly selected providers.

    ``configs`` contains already resolved/normalized provider configuration;
    provider hooks are deliberately not imported here. Runtime environments
    must be built separately with :func:`module_build.build_module_image`.
    """
    if purpose not in MODULE_PURPOSE_KINDS:
        raise ConfigSchemaError(f"unknown module artifact purpose: {purpose!r}")
    refs = tuple(sorted({ProviderRef.parse(ref) for ref in provider_refs}))
    if not refs or any(ref.category != "module" or ref.kind != MODULE_PURPOSE_KINDS[purpose] for ref in refs):
        raise ConfigSchemaError(f"{purpose} artifacts require explicit module:{MODULE_PURPOSE_KINDS[purpose]} providers")
    normalized = deepcopy(configs or {})
    if not isinstance(normalized, dict) or set(normalized) - {str(ref) for ref in refs}:
        raise ConfigSchemaError("module artifact config keys must select its qualified providers")
    _canonical(normalized)
    snapshot = catalog.snapshot(provider_refs=refs, acquire=acquire)
    for source in snapshot.lock["sources"]:
        catalog.source_root(source, acquire=acquire)
    snapshot = catalog.snapshot(provider_refs=refs)
    store = _store_directory(store_root)
    with tempfile.TemporaryDirectory(prefix=".module-staging-", dir=store) as temporary:
        stage = Path(temporary)
        locations = {"projects": {}, "sources": {}}
        for source in sorted(snapshot.lock["sources"]):
            relative = f"sources/{source}"
            destination = _bounded(stage, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_source(catalog.source_root(source), destination)
            locations["sources"][source] = relative
            if source.endswith("/self"):
                locations["projects"][source.split("/")[0]] = relative
        if catalog.snapshot(provider_refs=refs).lock != snapshot.lock:
            raise ConfigCompatibilityError("module selection changed while freezing its artifact; retry")
        registry = {"schema_version": "ovlab.extensions/v1", "projects": {}}
        packages = {}
        for project in sorted(snapshot.lock["projects"]):
            metadata = snapshot.lock["projects"][project]
            relative = locations["projects"][project]
            registry["projects"][project] = {"source": {"kind": "local", "path": relative}, "manifest": metadata["manifest"]}
            source_root = stage / relative
            if not (source_root / "pyproject.toml").is_file():
                raise ConfigReferenceError(f"module project {project} requires pyproject.toml for isolated wheel builds")
            requirements = set()
            for ref in refs:
                if ref.project != project:
                    continue
                execution = snapshot.lock["providers"][str(ref)].get("execution", {})
                if not isinstance(execution, dict) or set(execution) - {"requirements"}:
                    raise ConfigSchemaError(f"module provider {ref} execution supports only requirements")
                if "requirements" in execution:
                    requirement = _relative(execution["requirements"])
                    if not _bounded(source_root, requirement).is_file():
                        raise ConfigReferenceError(f"module dependency lock is missing: {project}/{requirement}")
                    requirements.add(requirement)
            packages[project] = {"path": relative, "requirements": sorted(requirements)}
            config_root = catalog.project_manifest(project).get("configs", {}).get("root", "configs")
            source_configs = _bounded(source_root, config_root)
            if source_configs.is_dir():
                copied = stage / f"configs/modules/configs/{project}"
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source_configs, copied, symlinks=True)
        _write(stage, "configs/.ovlab-bundle.json", {"schema_version": ARTIFACT_SCHEMA, "purpose": purpose})
        _write(stage, "configs/extensions/registry.json", registry)
        _write(stage, "configs/extensions/lock.json", {"lock": snapshot.lock, "locations": locations})
        manifest = {"schema_version": ARTIFACT_SCHEMA, "purpose": purpose,
                    "selection_sha256": snapshot.sha256, "lock": snapshot.lock,
                    "configs": normalized, "packages": packages, "files": _inventory(stage)}
        digest = hashlib.sha256(_canonical(manifest)).hexdigest()
        manifest["artifact_id"] = f"module-{digest}"
        _write(stage, "artifact.json", manifest)
        target = store / manifest["artifact_id"]
        lock_path = store / ".publish.lock"
        if lock_path.is_symlink():
            raise ConfigReferenceError("module artifact publication lock cannot be a symlink")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists() or target.is_symlink():
                return verify_module_artifact(target, expected_sha256=digest)
            verify_module_artifact(stage, expected_sha256=digest)
            for directory, _, files in os.walk(stage):
                for name in files:
                    path = Path(directory) / name
                    if not path.is_symlink():
                        path.chmod(0o444 | (path.stat().st_mode & 0o111))
            os.replace(stage, target)
        # TemporaryDirectory expects the original directory to remain available.
        stage.mkdir()
        return verify_module_artifact(target, expected_sha256=digest)
