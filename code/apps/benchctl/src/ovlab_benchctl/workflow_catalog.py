"""Build the portable editor catalog or resolve an active Studio registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

from .benchmark_plugins import extension_catalog
from .config_bundle import ConfigBundleBuilder
from .experiment_workflow import ExperimentWorkflow, _DEFAULT_WORKERS, _MAX_WORKERS, _read_spec
from .module_catalog import load_module_config
from .policy_plugins import call_plugin, plugin_for_type, registry_document
from .registry import registry_scope
from .source_checks import planning_sources
from .training_composition import load_training_document


ROOT = Path(__file__).resolve().parents[5]
EDITOR = Path("code/apps/workflow-builder")
ASSETS = ("index.html", "styles.css", "core.js", "dom.js", "studio.js", "blocks.js", "app.js")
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


def live_catalog(root, environment):
    """Use the selected checkout/registry, including independent CPU examples."""
    with registry_scope(root, environment, offline=True), planning_sources():
        catalog = _build_catalog(root, environment, private=False, live=True)
    if not catalog["workflows"]:
        for profile in catalog["evaluation"]:
            doc = profile["document"]
            if not doc.get("deployment") or not doc.get("reporting"):
                continue
            overview = next((r["ref"] for r in catalog["reports"] if r["ref"].endswith("/workflow.yaml")),
                            doc["reporting"]["config"])
            workflow = {"schema_version": "ovlab.experiment/v1", "kind": "workflow",
                        "id": doc["experiment"]["id"], "name": doc["experiment"]["name"],
                        "execution": {"max_workers": 1}, "reporting": {"config": overview},
                        "config": {"evaluate": {"profile": profile["ref"]}}, "execute": ["evaluate"]}
            catalog["workflows"].append({"ref": profile["ref"], "label": workflow["name"], "document": workflow})
    catalog["source_sha256"] = hashlib.sha256(_canonical(catalog).encode()).hexdigest()
    return catalog


def _build_catalog(root, environment, *, private, live=False):
    bundle = ConfigBundleBuilder(root, environment=environment)
    workflow = ExperimentWorkflow(root, environment=environment)
    registry = registry_document(root)
    catalog = {
        "version": 2, "private": private, "training": [], "evaluation": [], "workflows": [],
        "components": {}, "tasks": {}, "benchmark_tasks": {}, "excluded": [], "reports": [], "slots": {},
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
        collect(path, path.relative_to(root).as_posix(), local=live)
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
        for name, provider in manifest["providers"].items():
            if provider["kind"] == "policy":
                binding = provider.get("capabilities", {}).get("checkpoint_binding", {})
                catalog["slots"][f"plugin:policy:{project}/{name}"] = {
                    "quantization": provider.get("deployment", {}).get("quantization", []),
                    "adapters": binding.get("training_methods", []),
                    **manifest.get("studio", {}).get(name, {}),
                }
            declaration = provider.get("authoring", {}).get("task_groups")
            if not declaration:
                continue
            path = _input(project_root, declaration["path"])
            table = json.loads(path.read_text(encoding="utf-8"))
            indexed = (provider["kind"] == "benchmark" and
                       provider["authoring"].get("task_selection", {}).get("format") == "indices")
            groups = {}
            for row in table[declaration["collection"]]:
                group, label = row[declaration["group_by"]], row[declaration["label"]]
                if not isinstance(group, str) or not isinstance(label, str):
                    raise ValueError("authoring task groups and labels must be strings")
                labels = catalog["tasks"].setdefault(group, [])
                if label not in labels:
                    labels.append(label)
                if indexed:
                    # Evaluation indices belong to a provider, independently of training group names.
                    tasks = groups.setdefault(group, {})
                    index = row.get("index", len(tasks))
                    if type(index) is not int or index < 0 or index in tasks:
                        raise ValueError("benchmark task indices must be unique non-negative integers per suite")
                    instruction = row.get("instruction")
                    tasks[index] = instruction if isinstance(instruction, str) and instruction.strip() else label
            if groups:
                catalog["benchmark_tasks"][f"plugin:benchmark:{project}/{name}"] = groups
    return catalog


def catalog_bytes(catalog):
    # A local script keeps the editor usable without fetch() or a file:// server.
    payload = _canonical(catalog).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return ("// Generated by deploy/scripts/build-workflow-catalog.py; do not edit.\n"
            f"window.OVLAB_BUILDER_CATALOG = {payload};\n").encode()
