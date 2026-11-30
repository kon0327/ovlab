#!/usr/bin/env python3
"""Emit deterministic source provenance for an OVLAB Docker build context."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

# The build manifest also runs directly without the host Python environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/apps/benchctl/src"))


EXCLUDED_PREFIXES = (
    ".git/", "configs/", "experiments/", "runs/", "checkpoints/", "datasets/",
    "docs/", "notebooks/", "code/tests/", "code/policies/", "references/", "examples/", "external/", "plugins/", "modules/",
)


def _git(root: Path, *arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=root, check=check, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return result.stdout


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _included(relative: str) -> bool:
    # Root-level guides are excluded from the Docker build context. Editing one
    # must not invalidate images that contain exactly the same runtime source.
    if "/" not in relative and relative.endswith(".md"):
        return False
    # Registration is supplied separately as the resolved build secret. A new
    # unselected module must not change the bytes of an execution-role base.
    return not relative.startswith(EXCLUDED_PREFIXES) and relative not in {".git", "external"}


def _included_status(line: str) -> bool:
    """Return whether a porcelain row can change built image contents."""
    paths = line[3:].split(" -> ") if len(line) >= 4 else ()
    return any(_included(path.strip('"')) for path in paths)


def _submodule_changes(root: Path) -> list[dict[str, object]]:
    """Bind dirty source bytes to the manifest, beyond the submodule commit.

    HEAD plus these modifications/deletions identifies the source used in a
    build; the dirty boolean alone cannot distinguish two local implementations.
    """
    changed = _git(root, "diff", "--name-only", "-z", "HEAD", check=False).split("\0")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    rows = []
    for relative in sorted({name for name in (*changed, *untracked) if name}):
        path = root / relative
        if path.is_symlink():
            rows.append({"path": relative, "symlink": path.readlink().as_posix()})
        elif path.is_file():
            rows.append({"path": relative, "size": path.stat().st_size, "sha256": _sha(path)})
        elif not path.exists():
            rows.append({"path": relative, "deleted": True})
    return rows


def build_manifest(root: Path, *, registry=None, source_rows=None) -> dict[str, object]:
    root = root.resolve()
    head = _git(root, "rev-parse", "HEAD").strip()
    status = tuple(
        line
        for line in _git(root, "status", "--short", "--untracked-files=all").splitlines()
        if line and _included_status(line)
    )
    tracked = _git(root, "ls-files", "-z").split("\0")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    paths = sorted({item for item in (*tracked, *untracked) if item and _included(item)})
    submodule_rows = []
    submodule_paths: set[str] = set()
    for line in _git(root, "submodule", "status", "--recursive").splitlines():
        if not line:
            continue
        state, rest = line[0], line[1:]
        revision, path, *_ = rest.split()
        submodule_paths.add(path)
        dirty = bool(_git(root / path, "status", "--short", check=False).strip())
        submodule_rows.append({
            "path": path, "revision": revision, "state": state, "dirty": dirty,
            "dirty_files": _submodule_changes(root / path) if dirty else [],
        })

    files = []
    for relative in paths:
        if relative in submodule_paths:
            continue
        path = root / relative
        if path.is_file() and not path.is_symlink():
            files.append({"path": relative, "size": path.stat().st_size, "sha256": _sha(path)})
        elif path.is_symlink():
            files.append({"path": relative, "symlink": path.readlink().as_posix()})
    from ovlab_benchctl.policy_plugins import registry_document, registry_identity
    from ovlab_benchctl.plugin_sources import inspect_sources
    registry = registry if registry is not None else registry_document(root)
    source_rows = source_rows if source_rows is not None else inspect_sources(root, registry=registry)
    registered_sources = [{key: value for key, value in row.items() if key != "path"} for row in source_rows]
    payload = {
        "schema_version": "ovlab-source-manifest/1.0.0",
        "repository_revision": head,
        "dirty": bool(status) or any(row["dirty"] for row in submodule_rows) or any(row.get("dirty", False) for row in source_rows),
        "plugin_registry": registry,
        "plugin_registry_sha256": hashlib.sha256(json.dumps(registry, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "registered_sources": registered_sources,
        "status": list(status),
        "submodules": sorted(submodule_rows, key=lambda row: row["path"]),
        "files": files,
    }
    # A commit changes provenance but not the bytes copied into an image.
    # Keep the source hash stable when the same working tree is committed.
    content = {
        "schema_version": "ovlab-source-content/1.0.0",
        "files": files,
        "plugin_registry": registry,
        "registered_sources": registered_sources,
        "submodules": [
            {"path": row["path"], "revision": row["revision"],
             "dirty_files": row["dirty_files"]}
            for row in payload["submodules"]
        ],
    }
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":")).encode()
    payload["source_content_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.dumps(build_manifest(args.root), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(document, end="")
    else:
        args.output.write_text(document, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
