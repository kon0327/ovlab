#!/usr/bin/env python3
"""Build a public example catalog or a separate, explicitly private editor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / 'code/apps', ROOT / 'code/packages'):
    for source in sorted(directory.glob('*/src')):
        sys.path.insert(0, str(source))

from ovlab_benchctl.benchmark_plugins import extension_catalog
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.experiment_workflow import ExperimentWorkflow, _DEFAULT_WORKERS, _MAX_WORKERS, _read_spec
from ovlab_benchctl.module_catalog import load_module_config
from ovlab_benchctl.policy_plugins import call_plugin, plugin_for_type, registry_document
from ovlab_benchctl.registry import registry_scope
from ovlab_benchctl.source_checks import planning_sources
from ovlab_benchctl.training_composition import load_training_document


EDITOR = Path("code/apps/workflow-builder")
ASSETS = ("index.html", "styles.css", "core.js", "dom.js", "app.js")
# Deliberate distribution inputs. Do not glob a developer's working tree.
EXAMPLES = ("mock-smoke.yaml", "openvla-eval.yaml", "openvla-oft-eval.yaml", "plugin-pipeline-smoke.yaml")
COMPONENTS = {
    "benchmark": ("benchmarks/mock.yaml",),
    "policy": ("policies/mock.yaml",),
    "protocol": ("protocols/default.yaml", "protocols/smoke.yaml"),
    "metric_set": (),
    "artifact_store": ("artifacts/default.yaml",),
}
COMPONENT_KEYS = {"metric_set": "metrics", "artifact_store": "artifacts"}


def _portable(value):
    """Fail closed before replacing the distributed catalog."""
    if isinstance(value, dict):
        for key, child in value.items():
            _portable(key)
            _portable(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _portable(child)
    elif isinstance(value, str):
        if (value.startswith(("/", "~/", "file:", "experiments/", "configs/"))
                or re.search(r"""[\s"'(=](?:/[^\s/]|[a-zA-Z]:[\\/]|file://|~/)""", value)
                or PureWindowsPath(value).is_absolute()):
            raise ValueError("the public catalog contains a local path")


def _input(base, name):
    path = base / name
    if path.resolve() != path or not path.is_file() or not path.is_relative_to(base):
        raise ValueError("catalog input must be a regular file below its source root")
    return path


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_catalog(root=ROOT, *, private=False):
    root = Path(root).resolve()
    registry = _input(root, "plugins/registry.json")
    environment = {"OVLAB_EXTENSION_REGISTRY": str(registry)}
    if (root / "configs/.ovlab-bundle.json").exists():
        raise ValueError("build the editor from a source checkout, outside a frozen runtime bundle")
    for project, declaration in json.loads(registry.read_bytes())["projects"].items():
        source = declaration["source"]
        if source["kind"] == "local":
            directory = root / "modules" / project
            if source["path"] != f"modules/{project}" or directory.resolve() != directory:
                raise ValueError("catalog sources must be pinned Git projects or repository modules")
    with registry_scope(root, environment, offline=True), planning_sources():
        catalog = _build_catalog(root, environment, private=private)
    if not private:
        _portable(catalog)
    # Only portable inputs enter the identity, never timestamps or absolute checkout paths.
    digest = hashlib.sha256(registry.read_bytes() + b"\0" + _canonical(catalog).encode())
    catalog["source_sha256"] = digest.hexdigest()
    return catalog


def _build_catalog(root, environment, *, private):
    bundle = ConfigBundleBuilder(root, environment=environment)
    workflow = ExperimentWorkflow(root, environment=environment)
    registry = registry_document(root)
    catalog = {
        "version": 2, "private": private, "training": [], "evaluation": [], "workflows": [],
        "components": {}, "tasks": {}, "excluded": [], "reports": [],
        "plugins": registry["plugins"], "benchmarks": registry["benchmarks"],
        "execution": {"default_workers": _DEFAULT_WORKERS, "max_workers": _MAX_WORKERS},
    }

    def collect(path, reference, *, local=False, plugin=False, module=False, kind=None):
        try:
            raw = None
            if kind is None:
                raw = _read_spec(path)
                if not isinstance(raw, dict):
                    raise ValueError("expected a configuration mapping")
                kind = raw.get("kind")
                if not local and not (plugin or module):
                    _portable(raw)
            extra = {}
            if kind == "training":
                destination = catalog["training"]
                document = load_training_document(path, repository_root=root)
            elif kind == "experiment":
                destination = catalog["evaluation"]
                document = bundle.load_component(reference, kind, validate_document=not plugin)
            elif kind == "workflow" and not (plugin or module):
                destination = catalog["workflows"]
                document = raw
                plan = workflow.plan(path)
                # The full plan also contains local paths and execution context.
                training = {}
                for node in plan["nodes"]:
                    selected = node["configuration"].get("train")
                    if not selected:
                        continue
                    profile = selected["document"]
                    settings = profile["training"]
                    if ("checkpoint_from" in selected or "quantizer" in settings
                            or settings.get("mode") not in {"full", "peft"}):
                        raise ValueError("unsupported training stage")
                    training[node["path"]] = {"mode": settings["mode"],
                                              "gpu_count": profile.get("resources", {}).get("gpu_count")}
                extra["plan"] = {"steps": plan["steps"], "execution": plan["execution"], "training": training}
            elif kind in COMPONENTS and not local:
                destination = catalog["components"][COMPONENT_KEYS.get(kind, kind)]
                document = bundle.load_component(reference, kind, validate_document=not plugin)
                if plugin and kind == "policy":
                    owner = plugin_for_type(document["type"], root, provider=document.get("provider"))
                    call_plugin(owner, "validate_checkpoint_template", document, reference)
            elif module and kind == "report":
                destination = catalog["reports"]
                document = load_module_config(extensions, reference, expected_kind="report")
            else:
                return
            destination.append({"ref": reference, "label": document.get("id") or
                                document.get("experiment", {}).get("name") or path.stem,
                                "document": document, **extra})
        except (ValueError, RuntimeError, OSError) as exc:
            if not local:
                raise ValueError(f"cannot validate public catalog input {reference}") from exc
            # Exceptions may contain absolute paths or fragments of private input.
            catalog["excluded"].append({"ref": reference, "reason": "Unsupported or invalid local recipe"})

    for name in EXAMPLES:
        path = _input(root / "examples/experiments", name)
        collect(path, path.relative_to(root).as_posix())
    if private:
        for path in sorted((root / "experiments").rglob("*")):
            if (path.suffix.lower() not in {".yaml", ".yml", ".json"} or ".generated" in path.relative_to(root).parts
                    or path.resolve() != path or not path.is_file()):
                continue
            collect(path, path.relative_to(root).as_posix(), local=True)
    for kind, names in COMPONENTS.items():
        catalog["components"][COMPONENT_KEYS.get(kind, kind)] = []
        for name in names:
            collect(_input(root / "config", name), "ovlab://" + name, kind=kind)

    extensions = extension_catalog(root)
    project_roots = extensions.config_roots(category="plugin")
    for project, config_root in sorted(project_roots.items()):
        # Pinned plugin checkouts are verified before and after the operation.
        for path in sorted(config_root.rglob("*.yaml")):
            name = path.relative_to(config_root)
            if "examples" not in name.parts:
                collect(_input(config_root, name), f"plugin://{project}/{name.as_posix()}", plugin=True)
    for project, config_root in sorted(extensions.config_roots(category="module").items()):
        # Local modules can also contain untracked experiments. Read only declared templates.
        templates = extensions.project_manifest(project).get("configs", {}).get("templates", {})
        for kind in ("metric_set", "report"):
            for name in sorted(templates.get(kind, [])):
                if "examples" not in Path(name).parts:
                    collect(_input(config_root, name), f"module://{project}/{name}", module=True)

    for project in sorted(project_roots):
        manifest = extensions.project_manifest(project)
        project_root = extensions.project_root(project)
        for provider in manifest["providers"].values():
            declaration = provider.get("authoring", {}).get("task_groups")
            if not declaration:
                continue
            path = _input(project_root, declaration["path"])
            table = json.loads(path.read_text(encoding="utf-8"))
            for row in table[declaration["collection"]]:
                group, label = row[declaration["group_by"]], row[declaration["label"]]
                if not isinstance(group, str) or not isinstance(label, str):
                    raise ValueError("authoring task groups and labels must be strings")
                labels = catalog["tasks"].setdefault(group, [])
                if label not in labels:
                    labels.append(label)
    return catalog


def catalog_bytes(catalog):
    # A local script keeps the editor usable without fetch() or a file:// server.
    payload = _canonical(catalog).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return ("// Generated by deploy/scripts/build-workflow-catalog.py; do not edit.\n"
            f"window.OVLAB_BUILDER_CATALOG = {payload};\n").encode()


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--private", nargs="?", const=root / EDITOR / ".generated", type=Path, metavar="NEW_DIRECTORY",
                      help="export a standalone editor with local recipes to a new directory (default .generated/)")
    mode.add_argument("--check", action="store_true", help="compare the checked-in public snapshot without writing")
    args = parser.parse_args(argv)
    source = root / EDITOR
    target = source / "catalog.js"
    if args.private:
        destination = args.private.expanduser().absolute()
        if destination.exists() or destination.is_symlink() or destination.resolve() != destination:
            parser.error("--private requires a new directory outside symlinks")
        if destination.is_relative_to(root) and not destination.is_relative_to(source / ".generated"):
            parser.error("keep private bundles in the ignored .generated directory or outside the checkout")
    catalog = build_catalog(root, private=args.private is not None)
    data = catalog_bytes(catalog)
    if args.private:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp)
            for name in ASSETS:
                shutil.copyfile(_input(source, name), stage / name)
            (stage / "catalog.js").write_bytes(data)
            stage.rename(destination)
        print(f"Private editor: {destination / 'index.html'}")
    elif args.check:
        if target.read_bytes() != data:
            parser.error("public catalog is stale, run deploy/scripts/build-workflow-catalog.py")
    else:
        with tempfile.TemporaryDirectory(dir=source) as tmp:
            snapshot = Path(tmp) / "catalog.js"
            snapshot.write_bytes(data)
            snapshot.replace(target)
    print(f'{len(catalog["training"])} training profiles, {len(catalog["evaluation"])} evaluation profiles, '
          f'{len(catalog["workflows"])} workflows, {len(catalog["excluded"])} excluded')


if __name__ == "__main__":
    main()
