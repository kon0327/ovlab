"""Workflow specification, phase dependencies and canonical plan identity."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .errors import ConfigError, StrictYamlError
from .strict_yaml import loads as load_yaml


SCHEMA = "ovlab.experiment/v1"
PLAN_SCHEMA = "ovlab.experiment-plan/v1"
RESULT_SCHEMA = "ovlab.experiment-result/v1"
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PHASES = ("train", "evaluate")
_DEFAULT_WORKERS = 2
_MAX_WORKERS = 32
_RESERVED = {"train", "evaluate", "derived", "interactive", "isolated", "grouped"}
_COMPONENTS = {
    "benchmark": "benchmark", "policy": "policy", "metrics": "metric_set",
    "protocol": "protocol", "artifacts": "artifact_store",
}
_COMPONENT_DIRS = {
    "benchmark": "benchmarks", "policy": "policies", "metrics": "metrics",
    "protocol": "protocols", "artifacts": "artifacts",
}


class ExperimentSpecError(ConfigError):
    """An experiment tree cannot be planned safely."""


class ExperimentExecutionError(RuntimeError):
    """A planned experiment phase or required report failed."""


class ExperimentIntegrityError(RuntimeError):
    """An experiment's stored metadata or canonical evidence is inconsistent."""


def _object_pairs(pairs):
    document = {}
    for key, value in pairs:
        if key in document:
            raise ExperimentSpecError(f"duplicate JSON key: {key}")
        document[key] = value
    return document


def _keys(value, allowed, required, label):
    if not isinstance(value, dict):
        raise ExperimentSpecError(f"{label} must be an object")
    unknown, missing = set(value) - set(allowed), set(required) - set(value)
    if unknown or missing:
        raise ExperimentSpecError(f"{label}: unknown={sorted(unknown)}, missing={sorted(missing)}")


def _safe_id(value, label):
    if not isinstance(value, str) or len(value) > 120 or _SAFE.fullmatch(value) is None or value in _RESERVED:
        raise ExperimentSpecError(f"{label} must be a portable identifier")
    return value


def _merge(base, patch):
    """Object fields merge recursively; arrays and scalars replace entirely."""
    if not isinstance(base, dict) or not isinstance(patch, dict):
        return deepcopy(patch)
    result = deepcopy(base)
    for key, value in patch.items():
        result[key] = _merge(result[key], value) if key in result else deepcopy(value)
    return result


def _leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaves(child, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix


def _field_sources(base, reference, patches):
    sources = {field: reference for field in _leaves(base)}
    for node_path, patch in patches:
        for field in _leaves(patch):
            for prior in tuple(sources):
                if prior == field or prior.startswith(field + ".") or field.startswith(prior + "."):
                    del sources[prior]
            sources[field] = f"experiment:{node_path or '<root>'}:{field}"
    return sources


def _read_spec_source(path: Path):
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExperimentSpecError(f"cannot read experiment spec: {path}") from exc
    if len(raw) > 2_000_000:
        raise ExperimentSpecError("experiment spec exceeds 2 MB")
    is_yaml = path.suffix.lower() in {".yaml", ".yml"}
    try:
        if is_yaml:
            document = load_yaml(raw.decode("utf-8"), source=str(path))
        else:
            document = json.loads(raw, object_pairs_hook=_object_pairs)
    except (UnicodeError, json.JSONDecodeError, StrictYamlError) as exc:
        raise ExperimentSpecError(f"invalid experiment {'YAML' if is_yaml else 'JSON'}: {exc}") from exc
    return document, raw


def _read_spec(path: Path):
    return _read_spec_source(path)[0]


def _spec_hash(document):
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _validate_config(config, label):
    _keys(config, _PHASES, (), label)
    for phase, value in config.items():
        allowed = ("profile", "patch", "checkpoint_from")
        if phase == "evaluate":
            allowed += ("component_patches", "checkpoint")
        _keys(value, allowed, (), f"{label}.{phase}")
        if "profile" in value and (not isinstance(value["profile"], str) or not value["profile"]):
            raise ExperimentSpecError(f"{label}.{phase}.profile must be a nonempty path/name")
        if "patch" in value and not isinstance(value["patch"], dict):
            raise ExperimentSpecError(f"{label}.{phase}.patch must be an object")
        if "checkpoint" in value:
            if "checkpoint_from" in value:
                raise ExperimentSpecError("checkpoint and checkpoint_from are mutually exclusive")
            if not isinstance(value["checkpoint"], str) or not re.fullmatch("checkpoint-[0-9a-f]{32}", value["checkpoint"]):
                raise ExperimentSpecError("evaluate.checkpoint requires an immutable checkpoint ID")
        if "checkpoint_from" in value:
            source = value["checkpoint_from"]
            if (not isinstance(source, str) or source.startswith("/") or source.endswith("/") or
                    "//" in source or any(_SAFE.fullmatch(part) is None for part in source.split("/") if part)):
                raise ExperimentSpecError(f"{label}.{phase}.checkpoint_from must be a root-relative node path (empty for the root)")
        if "component_patches" in value:
            _keys(value["component_patches"], _COMPONENTS, (), f"{label}.{phase}.component_patches")
            if any(not isinstance(patch, dict) for patch in value["component_patches"].values()):
                raise ExperimentSpecError(f"{label}.{phase}.component_patches values must be objects")


def _validate_node(raw, path="", depth=0, counter=None):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if depth > 12 or counter[0] > 512:
        raise ExperimentSpecError("experiment tree exceeds 12 levels or 512 nodes")
    allowed = {"id", "name", "config", "execute", "depends_on", "children"}
    if depth == 0:
        allowed.update(("schema_version", "kind", "execution", "reporting"))
    _keys(raw, allowed, ("id",) if depth else ("schema_version", "kind", "id", "name", "reporting"), path or "root")
    if depth == 0 and raw["schema_version"] != SCHEMA:
        raise ExperimentSpecError(f"schema_version must be {SCHEMA}")
    if depth == 0 and raw["kind"] != "workflow":
        raise ExperimentSpecError("kind must be workflow")
    if depth == 0:
        from .models import ReportingSettings
        reporting = raw["reporting"]
        if not isinstance(reporting, dict):
            raise ExperimentSpecError("reporting must explicitly select a report module configuration")
        try:
            ReportingSettings(**reporting)
        except (TypeError, ValueError) as exc:
            raise ExperimentSpecError(f"invalid workflow reporting settings: {exc}") from exc
    if depth == 0 and "execution" in raw:
        _keys(raw["execution"], ("max_workers",), (), "execution")
        workers = raw["execution"].get("max_workers", _DEFAULT_WORKERS)
        if type(workers) is not int or not 1 <= workers <= _MAX_WORKERS:
            raise ExperimentSpecError(f"execution.max_workers must be between 1 and {_MAX_WORKERS}")
    _safe_id(raw["id"], f"{path or 'root'}.id")
    if "name" in raw and (not isinstance(raw["name"], str) or not raw["name"].strip()):
        raise ExperimentSpecError(f"{path or 'root'}.name must be a nonempty string")
    if "config" in raw:
        _validate_config(raw["config"], f"{path or 'root'}.config")
    execute = raw.get("execute", [])
    if not isinstance(execute, list) or any(item not in _PHASES for item in execute) or len(execute) != len(set(execute)):
        raise ExperimentSpecError(f"{path or 'root'}.execute must list unique train/evaluate phases")
    dependencies = raw.get("depends_on", [])
    if not isinstance(dependencies, list):
        raise ExperimentSpecError(f"{path or 'root'}.depends_on must be an array")
    for index, dependency in enumerate(dependencies):
        _keys(dependency, ("node", "phase"), ("node", "phase"), f"{path}.depends_on[{index}]")
        node = dependency["node"]
        if not isinstance(node, str) or any(_SAFE.fullmatch(part) is None for part in node.split("/") if part) or "//" in node or node.startswith("/") or node.endswith("/"):
            raise ExperimentSpecError(f"{path}.depends_on[{index}].node is invalid")
        if dependency["phase"] not in _PHASES:
            raise ExperimentSpecError(f"{path}.depends_on[{index}].phase is invalid")
    children = raw.get("children", [])
    if not isinstance(children, list):
        raise ExperimentSpecError(f"{path or 'root'}.children must be an array")
    names = set()
    for child in children:
        if not isinstance(child, dict) or "id" not in child:
            raise ExperimentSpecError(f"{path or 'root'}.children entries need an id")
        child_id = _safe_id(child["id"], "child.id")
        if child_id in names:
            raise ExperimentSpecError(f"duplicate child id {child_id!r} below {path or '<root>'}")
        names.add(child_id)
        _validate_node(child, f"{path}/{child_id}".strip("/"), depth + 1, counter)


def _apply_phase_config(inherited, node_config, node_path):
    state = deepcopy(inherited)
    for phase, value in node_config.items():
        current = state.setdefault(phase, {"profile": None, "patches": [], "component_patches": {}})
        if "profile" in value:
            current["profile"] = value["profile"]
            current["profile_source"] = node_path or "<root>"
        for key in ("checkpoint", "checkpoint_from"):
            if key in value:
                current[key] = value[key]
        if "checkpoint" in current and "checkpoint_from" in current:
            raise ExperimentSpecError("checkpoint and checkpoint_from are mutually exclusive, including inherited inputs")
        if value.get("patch"):
            current["patches"].append((node_path, value["patch"]))
        for kind, patch in value.get("component_patches", {}).items():
            current["component_patches"].setdefault(kind, []).append((node_path, patch))
    return state


def _visit(raw, inherited=None, path=""):
    state = _apply_phase_config(inherited or {}, raw.get("config", {}), path)
    yield raw, path, state
    for child in raw.get("children", []):
        child_path = f"{path}/{child['id']}".strip("/")
        yield from _visit(child, state, child_path)


def _dependency_graph(nodes, selected):
    tasks = {(node["path"], phase): (node, phase) for node in nodes for phase in node["execute"] if node["path"] in selected}
    edges = {key: set() for key in tasks}
    for (path, phase), (node, _) in tasks.items():
        if phase == "evaluate" and (path, "train") in tasks:
            edges[(path, phase)].add((path, "train"))
        configuration = node.get("configuration", {}).get(phase, {})
        if "checkpoint_from" in configuration:
            source = (configuration["checkpoint_from"], "train")
            if source not in tasks:
                raise ExperimentSpecError(f"{path or '<root>'} checkpoint_from refers to an unselected/missing training phase {source}")
            edges[(path, phase)].add(source)
        for dependency in node["depends_on"]:
            key = dependency["node"], dependency["phase"]
            if key not in tasks:
                raise ExperimentSpecError(f"{path or '<root>'} depends on unselected/missing phase {key}")
            if key == (path, phase):
                raise ExperimentSpecError("a phase cannot depend on itself")
            edges[(path, phase)].add(key)
    return tasks, edges


def _topological_steps(nodes, selected):
    tasks, edges = _dependency_graph(nodes, selected)
    result = []
    pending = {key: set(value) for key, value in edges.items()}
    while pending:
        ready = next((key for key, dependencies in pending.items() if not dependencies), None)
        if ready is None:
            raise ExperimentSpecError("experiment phase dependency cycle")
        node, phase = tasks[ready]
        result.append({"node": node["path"], "phase": phase})
        del pending[ready]
        for dependencies in pending.values():
            dependencies.discard(ready)
    return result


def _write_json(path, document):
    from ovlab_core.artifact_identity import atomic_json
    atomic_json(path, document, exclusive=False, mode=0o640)
