"""Operation-local extension registry selection shared across all provider kinds."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path

INSTALLED_REGISTRY = Path("/usr/share/ovlab/extension-registry.json")
RUNTIME_SCHEMA = "ovlab.runtime-catalog/v1"
_ROOT = ContextVar("ovlab_plugin_repository_root", default=None)
_UNSET = object()
_REGISTRY = ContextVar("ovlab_plugin_registry_override", default=_UNSET)
_OFFLINE = ContextVar("ovlab_plugin_project_offline", default=False)


@contextmanager
def registry_scope(repository_root, environment=None, *, offline=None):
    token = _ROOT.set(repository_root or _ROOT.get())
    override = _REGISTRY.set(environment.get("OVLAB_EXTENSION_REGISTRY")) if environment is not None else None
    network = _OFFLINE.set(offline) if offline is not None else None
    try:
        yield
    finally:
        _ROOT.reset(token)
        if override is not None:
            _REGISTRY.reset(override)
        if network is not None:
            _OFFLINE.reset(network)


def with_registry(method):
    """Apply an orchestrator's explicit environment without mutating os.environ."""
    @wraps(method)
    def scoped(self, *args, **kwargs):
        values = kwargs.get("environment", getattr(self, "environment", None))
        from .execution_artifacts import artifact_scope
        with registry_scope(self.repository_root, values), artifact_scope(values):
            return method(self, *args, **kwargs)
    return scoped


def repository_path(repository_root=None):
    return Path(repository_root or _ROOT.get() or os.environ.get("OVLAB_ROOT", Path(__file__).resolve().parents[5])).resolve()


def registry_path(repository_root=None, explicit=None, *, environment=None):
    """Choose one registry. A frozen bundle always uses its selected closure."""
    root = repository_path(repository_root)
    local = root / "configs/extensions/registry.json"
    if (root / "configs/.ovlab-bundle.json").is_file():
        return local
    selected = _REGISTRY.get() if environment is None else environment.get("OVLAB_EXTENSION_REGISTRY")
    if selected is _UNSET:
        selected = os.environ.get("OVLAB_EXTENSION_REGISTRY")
    configured = explicit or selected
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else root / path
    candidates = (local, root / "plugins/registry.json", INSTALLED_REGISTRY,
                  Path(__file__).with_name("plugins") / "registry.json")
    return next((path for path in candidates if path.is_file()), candidates[-1])
