"""Locate registered project and control code in selected or sealed workers."""
from pathlib import Path
import re

from .errors import ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog, validate_source
from .registry import _OFFLINE

_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")


def project_root(name, root, registry):
    """Project paths are always resolved through the selected source bindings."""
    if name not in registry.get("projects", {}):
        raise ConfigReferenceError(f"unknown plugin project: {name}")
    catalog = ExtensionCatalog.from_runtime_registry(root, registry)
    return catalog.project_root(name)


def control_source_root(name, root, registry, *, acquire=True):
    """Locate an explicit Python control dependency independently of external/.

    Pinned dependencies use the same isolated source preparation as builds. They
    may be shared across model projects without depending on a development
    checkout, and frozen workers use their bundled local source directly.
    """
    root = Path(root).resolve()
    acquire = acquire and not _OFFLINE.get()
    if "/" in name:
        ExtensionCatalog._owned_ref(name, "control source")
    elif not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ConfigSchemaError(f"invalid control source identifier: {name}")
    try:
        source = registry["sources"][name]
    except KeyError as exc:
        raise ConfigReferenceError(f"unknown control source: {name}") from exc
    validate_source(source, "extension source")
    bundled = root / "configs/plugins/sources" / name
    if (root / "configs/.ovlab-bundle.json").is_file():
        if bundled.is_symlink() or not bundled.resolve().is_relative_to(root):
            raise ConfigReferenceError("bundled control source escapes its runtime root")
        if bundled.is_dir():
            return bundled.resolve()
        raise ConfigReferenceError(f"control source {name} is missing from the frozen bundle")
    if source["kind"] == "local":
        path = Path(source["path"]).expanduser()
        path = (path if path.is_absolute() else root / path).resolve()
        if not path.is_dir():
            raise ConfigReferenceError(f"control source does not exist: {path}")
        return path
    if "/" in name:
        catalog = ExtensionCatalog.from_runtime_registry(root, registry)
        return catalog._git_root(source, acquire=False)
    cache = root / "plugins/.cache/control" / name / source["commit"]
    for parent in (root / "plugins", root / "plugins/.cache", root / "plugins/.cache/control",
                   cache.parent, cache):
        if parent.is_symlink():
            raise ConfigReferenceError("control source cache cannot contain symlinks")
    from .plugin_sources import prepared_sources
    with prepared_sources(cache, [name], registry={"sources": {name: source}}, offline=not acquire):
        from .plugin_sources import _destination
        return _destination(cache, name)
