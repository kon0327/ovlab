"""Resolve test imports from one registry, without network acquisition."""
import argparse
from io import BytesIO
from pathlib import Path
import importlib.util
import json
import os
import shutil
import subprocess
from zipfile import ZipFile

from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchctl.source_checks import extension_cache


ROOT = Path(__file__).resolve().parents[2]


def stage_quic(source, workspace, catalog):
    """Export both runtime packages from the selected provider's exact Git objects."""
    manifest = catalog.project_manifest("openvla-quic")
    paths = []
    for name, package in (("openvla-quic", "quic_petf"), ("quic-peft-vla", "src/quic_petf_vla")):
        pin = manifest["sources"][name]
        if pin["kind"] != "git":
            raise ValueError(f"{name} requires an immutable Git revision for runtime tests")
        cache = extension_cache(catalog.root, pin) / "external/project"
        if cache.exists() or cache.is_symlink():
            checkout = catalog.source_root(f"openvla-quic/{name}")
        else:
            # A local repository may contain the pinned objects at a different HEAD.
            # Never import its working tree or switch its branch.
            checkout = (source / "external" / name).resolve()
        git = ["git", "--no-replace-objects", "-c", "protocol.allow=never", "-C", checkout]
        if (not checkout.is_dir() or checkout.resolve() != checkout
                or subprocess.check_output([*git, "remote", "get-url", "origin"], text=True).strip() != pin["url"]):
            raise ValueError(f"missing matching local Git source for {name} at {pin['commit']}")
        archive = subprocess.check_output([*git, "archive", "--format=zip", pin["commit"], "--", package])
        destination = workspace / "external" / name
        destination.mkdir(parents=True)
        with ZipFile(BytesIO(archive)) as files:
            files.extractall(destination)
        if not (destination / package / "__init__.py").is_file():
            raise ValueError(f"{name} at {pin['commit']} lacks {package}")
        paths.append((destination / package).parent)
    return paths


def stage_registry(workspace, source_root, registry_path):
    """Rebase explicitly selected development projects without copying personal trees."""
    catalog = ExtensionCatalog(source_root, registry_path=registry_path, offline=True)
    document = catalog.document
    for name, project in document["projects"].items():
        source = project["source"]
        if source["kind"] != "local":
            continue
        origin = catalog.project_root(name)
        if origin.is_relative_to(catalog.root):
            staged = workspace / origin.relative_to(catalog.root)
            if (staged / project.get("manifest", "extension.json")).is_file():
                source["path"] = str(staged)
                continue
        source["path"] = str(origin)
    target = workspace / "configs/.pytest-registry.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(document, stream)
    return target


def extension_paths(workspace, stage_from=None, *, quic=False):
    catalog = ExtensionCatalog(workspace, offline=True)
    source = ExtensionCatalog(stage_from, document=catalog.document, offline=True) if stage_from else catalog
    paths = []
    for project, registration in catalog.document["projects"].items():
        if stage_from and registration["source"]["kind"] == "git":
            original = source.project_root(project)
            shutil.copytree(original, workspace / original.relative_to(stage_from), symlinks=True)
        manifest = catalog.project_manifest(project)
        roots = [catalog.project_root(project)]
        controls = dict.fromkeys(name for provider in manifest["providers"].values()
                                 for name in provider.get("control_sources", []))
        for name in controls:
            reference = f"{project}/{name}"
            if stage_from and manifest["sources"][name]["kind"] == "git":
                original = source.source_root(reference)
                target = workspace / original.relative_to(stage_from)
                if not target.exists():
                    shutil.copytree(original, target, symlinks=True)
            roots.append(catalog.source_root(reference))
        for directory in roots:
            path = directory / "src" if (directory / "src").is_dir() else directory
            if path not in paths:
                paths.append(path)
    if quic and importlib.util.find_spec("torch") is not None:
        if not stage_from:
            raise ValueError("QuIC runtime tests require an isolated test workspace")
        paths.extend(stage_quic(stage_from, workspace, source))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-from", type=Path)
    parser.add_argument("--quic", action="store_true")
    parser.add_argument("--registry-from", type=Path)
    args = parser.parse_args()
    if args.registry_from:
        if not args.stage_from:
            parser.error("--registry-from requires --stage-from")
        stage_registry(ROOT, args.stage_from, args.registry_from)
    print(os.pathsep.join(map(str, extension_paths(ROOT, args.stage_from, quic=args.quic))))
