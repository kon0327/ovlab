"""Register extension projects and resolve control sources in workers."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from .errors import ConfigCompatibilityError, ConfigReferenceError, ConfigSchemaError
from .extensions import ExtensionCatalog, read_document, validate_source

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
    from .registry import _OFFLINE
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


def _write_extension_registry(target, document, *, expected):
    """Publish cooperating registry writers under one stable advisory lock."""
    import fcntl
    import os
    import tempfile

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.ovlab.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    # Keep the lock file: unlinking it could let a third writer bypass a waiter
    # still holding the old inode. These generated sidecars are ignored by Git.
    with os.fdopen(descriptor, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = target.read_bytes() if target.is_file() and not target.is_symlink() else None
        if (target.is_symlink() or (target.exists() and not target.is_file()) or current != expected):
            raise ConfigCompatibilityError('registry changed during candidate validation; preserving the new contents')
        descriptor, temporary = tempfile.mkstemp(prefix='.extension-registry-', dir=target.parent)
        try:
            with os.fdopen(descriptor, 'w') as stream:
                json.dump(document, stream, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)


def register_extension_project(root, location, *, commit=None, registry_path=None,
                               dry_run=False, category='plugin'):
    """Register one explicitly acquired project in the shared extension registry."""
    from .extensions import acquire_manifest
    from .registry import registry_path as default_registry
    root = Path(root).resolve()
    local = Path(location).expanduser()
    local = local if local.is_absolute() else root / local
    manifest_name = 'extension.json'
    if local.is_dir() and commit is None:
        manifest = read_document(local / manifest_name)
        if manifest.get("schema_version") != "ovlab.extension/v1":
            raise ConfigSchemaError("registration requires an ovlab.extension/v1 manifest")
        source = {'kind': 'local', 'path': str(local.resolve())}
    else:
        source = {'kind': 'git', 'url': str(location), 'commit': commit}
        validate_source(source, "extension source")
        if dry_run:
            return {'project': None, 'source': source, 'category': category,
                    'action': 'acquire-manifest-and-register', 'side_effects_performed': False}
        _, manifest = acquire_manifest(root, source, manifest_name)
    name = manifest.get('id')
    if manifest.get('category') != category:
        raise ConfigCompatibilityError(f'expected a {category} project, found {manifest.get("category")!r}')
    target = Path(registry_path).expanduser() if registry_path else root / 'configs/extensions/registry.json'
    target = target if target.is_absolute() else root / target
    before = target.read_bytes() if target.is_file() else None
    document = read_document(target) if target.is_file() else read_document(default_registry(root))
    if document.get('schema_version') != 'ovlab.extensions/v1':
        raise ConfigCompatibilityError('extension registration requires an ovlab.extensions/v1 registry')
    registration = {'source': source, 'manifest': manifest_name}
    existing = document['projects'].get(name)
    if existing is not None:
        prior = deepcopy(existing)
        prior.setdefault('manifest', 'extension.json')
        if prior.get('source', {}).get('kind') == source['kind'] == 'local':
            original = Path(prior['source']['path']).expanduser()
            prior['source']['path'] = str((original if original.is_absolute() else root / original).resolve())
        if prior != registration:
            raise ConfigCompatibilityError(f'extension {name} is already registered with another source')
    document['projects'][name] = existing or registration
    catalog = ExtensionCatalog(root, document=document)
    checked = catalog.project_manifest(name)
    if not dry_run:
        _write_extension_registry(target, document, expected=before)
    return {'project': name, 'category': category, 'registry': str(target), 'source': source,
            'providers': list(checked['providers']), 'side_effects_performed': not dry_run}


def update_extension_project(root, name, *, commit, expected_commit, registry_path=None,
                             dry_run=False, category='plugin'):
    """Advance one same-origin Git binding after controls/templates validate.

    Dry-run only describes the transition; it does not fetch candidate code.
    Applying requires an explicit old pin and preserves the registry on failure.
    Runtime/image qualification is deliberately a separate caller-owned gate.
    """
    from .extension_sources import prepare_projects
    from .plugin_catalog import check_project
    from .registry import registry_scope
    import tempfile

    root = Path(root).resolve()
    target = Path(registry_path).expanduser() if registry_path else root / 'configs/extensions/registry.json'
    target = target if target.is_absolute() else root / target
    if target.is_symlink():
        raise ConfigCompatibilityError('registry update requires a regular registry file')
    if not target.is_file():
        raise ConfigCompatibilityError('copy a complete registry into a user registry before updating a pin')
    before = target.read_bytes()
    document = read_document(target)
    catalog = ExtensionCatalog(root, document=document)
    registration = deepcopy(catalog.document['projects'].get(name))
    if registration is None:
        raise ConfigCompatibilityError(f'unknown extension project: {name}')
    previous = registration['source']
    if previous['kind'] != 'git':
        raise ConfigCompatibilityError('pin updates require an existing Git source; register local development separately')
    validate_source({**previous, 'commit': expected_commit}, "extension source")
    validate_source({**previous, 'commit': commit}, "extension source")
    if previous['commit'] != expected_commit:
        raise ConfigCompatibilityError(f'extension {name} no longer matches the expected commit')
    selected = {**previous, 'commit': commit}
    result = {'project': name, 'category': category, 'registry': str(target),
              'previous_source': previous, 'source': selected,
              'side_effects_performed': False, 'candidate_checked': False, 'runtime_tested': False}
    # Manifest/category checking is intentionally deferred together with source
    # acquisition in dry-run. No network or original cache mutation is allowed.
    if dry_run:
        return result
    candidate = deepcopy(document)
    candidate['projects'][name]['source'] = selected
    with tempfile.TemporaryDirectory(prefix='ovlab-update-') as temporary:
        probe = Path(temporary) / 'registry.json'
        probe.write_text(json.dumps(candidate))
        # Bind all local registrations to the original OVLAB root. The private
        # registry file is an override, not a new relative-path origin.
        with registry_scope(root, {'OVLAB_EXTENSION_REGISTRY': str(probe)}):
            prepare_projects(root, [name], controls=True)
            checked = check_project(root, name, category=category)
    result.update(candidate_checked=True, checks=checked['checks'],
                  template_checks=checked['template_checks'])
    _write_extension_registry(target, candidate, expected=before)
    result['side_effects_performed'] = True
    return result
