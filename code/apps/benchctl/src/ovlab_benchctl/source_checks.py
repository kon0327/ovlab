"""Verify pinned checkouts at the boundaries of read-only planning operations."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import json
from pathlib import Path
import subprocess

from .errors import ConfigCompatibilityError, ConfigReferenceError


_EXCLUDED = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ovlab-source.json"}
_GENERATED_METADATA_SUFFIXES = (".egg-info", ".dist-info")


def extension_cache(root, source):
    """Select a shared cache entry by immutable Git origin and revision."""
    selection = {key: source[key] for key in ("kind", "url", "commit")}
    payload = json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    root = Path(root).resolve()
    cache = root / "plugins/.cache/extensions" / hashlib.sha256(payload).hexdigest()
    current = root
    for part in cache.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ConfigReferenceError("extension cache cannot contain symlinks")
    return cache


def cached_checkout(root, source, *, reuse=False):
    cache = extension_cache(root, source)
    path = cache / "external/project"
    if path.is_symlink() or path.parent.is_symlink():
        raise ConfigReferenceError("extension checkout cannot be a symlink")
    if not path.is_dir():
        return None
    PinnedCheckout(path, source["url"], source["commit"]).verify(reuse=reuse)
    return path


def excluded_source_path(relative):
    """Match generated source artifacts excluded from the Docker context."""
    path = Path(relative)
    if any(part in _EXCLUDED or part.endswith(_GENERATED_METADATA_SUFFIXES) for part in path.parts):
        return True
    if path.suffix in {".pyc", ".pyo"}:
        return True
    return "rollouts" in path.parts[:-1] and path.suffix == ".mp4"


def git_output(path, *args, check=True):
    result = subprocess.run(["git", "-C", str(path), *args], text=True, capture_output=True)
    if check and result.returncode:
        raise ConfigReferenceError(f"Git source operation failed: {result.stderr.strip()}")
    return result.stdout if "-z" in args else result.stdout.rstrip("\n")


def uncommitted_files(path):
    """Include Git-ignored files that our source snapshot would also include."""
    changed = git_output(path, "diff", "--name-only", "-z", "HEAD").split("\0")
    untracked = git_output(path, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    ignored = git_output(path, "ls-files", "--others", "--ignored", "--exclude-standard", "-z").split("\0")
    # Never discard tracked edits, including edits to files excluded from the
    # build: a checkout of another revision must not overwrite local work.
    return sorted({name for name in changed if name} | {
        name for name in (*untracked, *ignored) if name and not excluded_source_path(name)
    })


@dataclass(frozen=True)
class PinnedCheckout:
    path: Path
    url: str
    commit: str

    def _check(self):
        path = self.path
        git_dir = path / ".git"
        if path.resolve() != path or git_dir.is_symlink() or not git_dir.exists():
            raise ConfigCompatibilityError(f"extension cache is not a Git checkout: {path}")
        origin = git_output(path, "remote", "get-url", "origin")
        if origin.rstrip("/").removesuffix(".git") != self.url.rstrip("/").removesuffix(".git"):
            raise ConfigCompatibilityError("cached extension origin differs from its registered source")
        if git_output(path, "rev-parse", "HEAD") != self.commit or uncommitted_files(path):
            raise ConfigCompatibilityError(
                "cached extension differs from its pinned commit; register edited code as a local source"
            )

    def verify(self, *, reuse: bool):
        checked = _checked.get() if reuse else None
        if checked is not None and self in checked:
            return
        self._check()
        if checked is not None:
            _checked.set(checked | {self})


_checked: ContextVar[frozenset[PinnedCheckout] | None] = ContextVar("planning_checkouts", default=None)


@contextmanager
def planning_sources():
    """Share successful checks across nested readers. Reject drift before returning a plan."""
    if _checked.get() is not None:
        yield
        return
    token = _checked.set(frozenset())
    try:
        yield
        for checkout in _checked.get():
            checkout.verify(reuse=False)
    finally:
        _checked.reset(token)


def preview_sources(method):
    """Execution and publication must not reuse checks made by a preview."""
    @wraps(method)
    def wrapped(*args, **kwargs):
        if kwargs.get("dry_run"):
            with planning_sources():
                return method(*args, **kwargs)
        token = _checked.set(None)
        try:
            return method(*args, **kwargs)
        finally:
            _checked.reset(token)
    return wrapped
