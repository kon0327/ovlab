"""Resolve training, evaluation and workflow sources into one experiment tree.

The JSON or YAML document is an orchestration layer over the existing, validated
training profiles and evaluation experiments.  Every selected phase resolves
to an ordinary OVLAB YAML configuration before any workload is started.
"""

from __future__ import annotations

from copy import deepcopy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import uuid

from .config_bundle import ConfigBundleBuilder
from .strict_yaml import dumps
from .training_composition import load_training_document
from .training_profiles import TrainingProfile
from .schema import validate
from .source_checks import planning_sources
from .registry import with_registry
from .workflow_events import publish
from .workflow_targets import apply_target, endpoint_port, target_environment
from .workflow_plan import (
    PLAN_SCHEMA, RESULT_SCHEMA, SCHEMA, ExperimentExecutionError, ExperimentIntegrityError,
    ExperimentSpecError, _COMPONENTS, _COMPONENT_DIRS, _DEFAULT_WORKERS, _MAX_WORKERS, _PHASES, _SAFE,
    _dependency_graph, _field_sources, _merge, _read_spec, _read_spec_source, _safe_id,
    _spec_hash, _topological_steps, _validate_node, _visit, _write_json,
)
from ovlab_core.experiment_scope import ExperimentScope


class _StepFailure(Exception):
    def __init__(self, cause: BaseException, record: dict[str, object] | None):
        super().__init__(str(cause))
        self.cause = cause
        self.record = record


def build_experiment_index(plan, result, export_root: Path, *, repository_root=None, environment=None):
    """Render an explicitly selected module for callers needing its HTML bytes."""
    from .report_workflow import render_workflow_overview
    root = Path(export_root).resolve()
    values = dict(os.environ if environment is None else environment)
    values.setdefault("OVLAB_EXPORTS_ROOT", str(root.parent))
    values.setdefault("OVLAB_RUNS_ROOT", str(root.parent.parent / "runs"))
    published = render_workflow_overview(repository_root or values.get("OVLAB_ROOT") or Path.cwd(),
        values, plan, result, root)
    return (Path(published["output"]) / "index.html").read_text(encoding="utf-8")


def _publish_experiment_index(plan, result, export_root: Path, *, repository_root=None,
                              environment=None, runner=None):
    from .report_workflow import publish_workflow_overview
    values = dict(os.environ if environment is None else environment)
    return publish_workflow_overview(repository_root or values.get("OVLAB_ROOT") or Path.cwd(),
                                     values, plan, result, export_root, runner=runner)


class ExperimentWorkflow:
    def __init__(self, repository_root: str | Path, *, environment=None, runner=None, target=None):
        self.repository_root = Path(repository_root).expanduser().resolve()
        self.config_root = self.repository_root / "configs"
        self.environment = dict(os.environ if environment is None else environment)
        self.target = None
        if target is not None:
            from .workflow_targets import resolve_target
            self.target = resolve_target(self.repository_root, target)
            self.environment = target_environment(self.target, self.environment)
        self.runner = runner
        self.on_created = None
        self.pause_signal = None
        self._workflow_lock_fd = None
        self.bundle = ConfigBundleBuilder(self.repository_root, environment=self.environment)
        self._process_lock = threading.Lock()
        self._active_processes: set[subprocess.Popen] = set()
        self._cancelled = threading.Event()

    def _publish_overview(self, plan, result, export_root):
        environment = {**self.environment, "OVLAB_EXPERIMENT_ID": result["experiment_id"],
            "OVLAB_EXPERIMENT_NODE": "", "OVLAB_EXPORTS_ROOT": str(Path(export_root).parent),
            "OVLAB_RUNS_ROOT": str(Path(result["runs_root"]).parent)}
        return _publish_experiment_index(plan, result, export_root, repository_root=self.repository_root,
                                        environment=environment, runner=self.runner)

    def _spec_path(self, reference: str | Path) -> Path:
        if str(reference).startswith(("plugin:", "module:", "ovlab:")):
            return self.bundle.references.source(str(reference))
        path = Path(reference).expanduser()
        if path.is_absolute():
            return path.resolve()
        local = path.resolve()
        if local.is_file():
            return local
        direct = (self.repository_root / path).resolve()
        if direct.is_file():
            return direct
        names = {path.name} if path.suffix else {path.name + suffix for suffix in (".yaml", ".yml", ".json")}
        candidates = []
        for section in ("experiments/workflows", "experiments/training", "experiments/evaluation", "examples/experiments"):
            base = self.repository_root / section
            for candidate in base.rglob("*"):
                if candidate.name in names and ".generated" not in candidate.parts and candidate.is_file():
                    # Qualified section-relative names disambiguate equal basenames.
                    if len(path.parts) == 1 or candidate.relative_to(base).with_suffix("") == path.with_suffix(""):
                        candidates.append(candidate)
        if len(candidates) > 1:
            raise ExperimentSpecError(f"experiment name {str(reference)!r} is ambiguous; use a path: " + ", ".join(str(p) for p in sorted(candidates)))
        return candidates[0] if candidates else direct

    def _normalized_spec(self, path, raw):
        """Put standalone training/evaluation through the same tree owner."""
        if not isinstance(raw, dict):
            raise ExperimentSpecError("experiment must be an object")
        if raw.get("schema_version") == SCHEMA or raw.get("kind") == "workflow":
            return raw
        kind = raw.get("kind")
        if kind == "training":
            document = self._phase_document(path, "train")
            identifier, name, phase = document["id"], document["id"], "train"
        elif kind == "experiment":
            document = self._phase_document(path, "evaluate")
            identifier, name, phase = document["experiment"]["id"], document["experiment"]["name"], "evaluate"
        else:
            raise ExperimentSpecError("experiment kind must be workflow, training, or experiment (evaluation)")
        return {"schema_version": SCHEMA, "kind": "workflow", "id": identifier, "name": name,
                "config": {phase: {"profile": str(path)}}, "execute": [phase],
                "reporting": document.get("reporting", {"config": self.environment.get("OVLAB_REPORT_CONFIG", "")})}

    def _phase_document(self, path, phase):
        # Defaults may be partial. Validate the final document after workflow
        # patches, just as extends validates the final local configuration.
        if phase == "train":
            return load_training_document(path, expected_kind="training", repository_root=self.repository_root)
        try:
            reference = self.bundle.references.reference(path)
        except ValueError:
            return load_training_document(path, expected_kind="experiment", repository_root=self.repository_root)
        return self.bundle.load_component(reference, "experiment", validate_document=False)

    def _profile_path(self, reference, phase):
        if str(reference).startswith(("plugin:", "module:", "ovlab:")):
            candidate = self.bundle.references.source(str(reference))
        else:
            path = Path(reference).expanduser()
            if path.is_absolute():
                candidate = path.resolve()
            elif path.parts and path.parts[0] in {"configs", "config", "experiments", "examples"}:
                candidate = (self.repository_root / path).resolve()
            else:
                candidate = (self.repository_root / "experiments" / ("training" if phase == "train" else "evaluation") / path).resolve()
                if not candidate.is_file() and not candidate.suffix:
                    candidate = candidate.with_suffix(".yaml")
        if not candidate.is_file() or candidate.is_symlink():
            raise ExperimentSpecError(f"{phase} profile must be a regular file: {reference}")
        return candidate

    def _validate_component(self, document, reference, kind, *, checkpoint_template=False):
        if kind == "policy" and checkpoint_template and document.get("type") != "mock":
            from .schema import header, mapping
            from .policy_plugins import plugin_for_type, call_plugin
            header(document, reference, "policy", typed=True)
            mapping(document, reference, required=("schema_version", "kind", "type", "settings"), optional=("provider",))
            call_plugin(plugin_for_type(document["type"], self.repository_root, provider=document.get("provider")),
                        "validate_checkpoint_template", document, reference)
        else:
            validate(document, reference, kind, repository_root=self.repository_root)

    def _resolved_config(self, phase, state, preflight=False):
        path = self._profile_path(state["profile"], phase)
        try:
            reference = self.bundle.references.reference(path)
        except ValueError:
            reference = str(path)
        base = self._phase_document(path, phase)
        document = deepcopy(base)
        for _, patch in state["patches"]:
            document = _merge(document, patch)
        if phase == "train":
            if "checkpoint_from" in state:
                from .training_plugins import backend_for_profile
                document = dict(backend_for_profile(document, self.repository_root).validate_profile_template(document))
            else:
                document = TrainingProfile.from_document(document).as_dict()
        else:
            if "extends" in document:
                document.pop("extends")
            validate(document, reference, "experiment")
        if self.target:
            apply_target(self.target, document, phase, self.environment)
        result = {
            "profile": reference,
            "profile_source": state.get("profile_source", "<root>"),
            "document": document,
            "field_sources": _field_sources(base, reference, state["patches"]),
        }
        if "checkpoint_from" in state:
            result["checkpoint_from"] = state["checkpoint_from"]
        if phase == "evaluate":
            component_documents = {}
            components = {}
            template = "checkpoint_from" in state or "checkpoint" in state
            for kind, patches in state["component_patches"].items():
                component_ref = document["components"][kind]
                component_base = self.bundle.load_component(component_ref, _COMPONENTS[kind], validate_document=False)
                component = deepcopy(component_base)
                for _, patch in patches:
                    component = _merge(component, patch)
                component.pop("extends", None)
                components[kind] = component
                self._validate_component(component, component_ref, _COMPONENTS[kind],
                                         checkpoint_template=template)
                component_documents[kind] = {
                    "profile": component_ref,
                    "document": component,
                    "field_sources": _field_sources(component_base, component_ref, patches),
                }
            result["component_documents"] = component_documents
            # Bind external inputs which are still loaded by reference at execution.
            references = {}
            result["reference_hashes"] = references
            for kind, component_ref in document["components"].items():
                if kind not in component_documents:
                    component = self.bundle.load_component(component_ref, _COMPONENTS[kind], validate_document=False)
                    components[kind] = component
                    self._validate_component(component, component_ref, _COMPONENTS[kind],
                                             checkpoint_template=template)
                    if kind == "policy" and template:
                        component_documents[kind] = {
                            "profile": component_ref, "document": component,
                            "field_sources": _field_sources(component, component_ref, []),
                        }
                    else:
                        references[kind] = _spec_hash(component)
            registry = self.bundle.load_component(document["resources"]["registry"], "resource_registry")
            references["registry"] = _spec_hash(registry)
            if "checkpoint" in state:
                from .workflow_checkpoints import existing_source
                result["checkpoint"] = state["checkpoint"]
                result["checkpoint_source"] = existing_source(self.repository_root, self.environment, result)[0]
            if preflight:
                from .workflow_preflight import check_evaluation
                result["compatibility"] = check_evaluation(self.repository_root, self.environment, result, components)
        return result

    @with_registry
    @planning_sources()
    def plan(self, spec: str | Path, *, node: str | None = None, node_only=False,
             sequential=False, max_workers=None):
        if sequential and max_workers is not None:
            raise ExperimentSpecError("--sequential and --max-workers cannot be combined")
        if isinstance(spec, dict):
            spec_path, source = "<studio>", deepcopy(spec)
            if source.get("kind") != "workflow":
                raise ExperimentSpecError("in-memory plans require a workflow")
        else:
            spec_path = self._spec_path(spec)
            source = _read_spec(spec_path)
        raw = self._normalized_spec(spec_path, source)
        _validate_node(raw)
        workers = 1 if sequential else (raw.get("execution", {}).get("max_workers", _DEFAULT_WORKERS) if max_workers is None else max_workers)
        if type(workers) is not int or not 1 <= workers <= _MAX_WORKERS:
            raise ExperimentSpecError(f"max workers must be between 1 and {_MAX_WORKERS}")
        if node is not None and node and any(_SAFE.fullmatch(part) is None for part in node.split("/")):
            raise ExperimentSpecError("--node must be a slash-separated path of node IDs")
        root_id = _safe_id(raw["id"], "root.id")
        spec_hash = _spec_hash(source)
        entries = list(_visit(raw))
        paths = {path for _, path, _ in entries}
        selected_path = node or ""
        if selected_path not in paths:
            raise ExperimentSpecError(f"unknown experiment node: {selected_path}")
        selected = {selected_path} if node_only else {
            path for path in paths
            if not selected_path or path == selected_path or path.startswith(selected_path + "/")
        }
        nodes = []
        for item, path, state in entries:
            execute = item.get("execute", [])
            configuration = {}
            if path in selected:
                for phase in _PHASES:
                    phase_state = state.get(phase)
                    if phase_state and phase_state.get("profile"):
                        try:
                            configuration[phase] = self._resolved_config(phase, phase_state, phase in execute)
                        except (ValueError, RuntimeError, OSError, KeyError) as exc:
                            if phase != "evaluate":
                                raise
                            error = ExperimentSpecError(f"{path or '<root>'} evaluate: {exc}")
                            error.node = path
                            raise error from exc
                    elif phase in execute:
                        raise ExperimentSpecError(f"{path or '<root>'} executes {phase} without an inherited profile")
            nodes.append({
                "id": item["id"], "name": item.get("name", item["id"]), "path": path,
                "parent": path.rpartition("/")[0] if path else None,
                "execute": list(execute), "depends_on": deepcopy(item.get("depends_on", [])),
                "configuration": configuration,
                "children": [child["id"] for child in item.get("children", [])],
            })
        steps = _topological_steps(nodes, selected)
        by_path = {item["path"]: item for item in nodes}
        from .workflow_resume import rollout_settings
        rollouts = rollout_settings(self.environment)
        from .training_plugins import backend_for_profile
        for item in nodes:
            if item["path"] not in selected:
                continue
            training = item["configuration"].get("train", {})
            if "train" in item["execute"]:
                consumer = training["document"]
                if "checkpoint_from" in training or "quantizer" in consumer.get("training", {}):
                    backend = backend_for_profile(consumer, self.repository_root)
                    if "checkpoint_from" in training:
                        producer = by_path[training["checkpoint_from"]]["configuration"]["train"]["document"]
                        backend.validate_checkpoint_input(consumer, producer)
                    if "quantizer" in consumer.get("training", {}):
                        from .training_quantization import plan_quantizer
                        training["quantizer_selection"] = plan_quantizer(self.repository_root, consumer, backend)
            evaluation = item["configuration"].get("evaluate", {})
            if rollouts and "evaluate" in item["execute"]:
                deployment = evaluation["document"].get("deployment")
                if deployment is not None:
                    from .execution_bindings import evaluation_placement
                    if self.target:
                        bindings, engine = deployment["execution"], deployment["backend"]
                    else:
                        bindings, engine = evaluation_placement(deployment, self.environment)
                    if engine != "engines" or "endpoint" not in bindings.get("policy", {}):
                        raise ExperimentSpecError(
                            "distributed rollouts require the engines backend and a TCP policy endpoint")
            if "evaluate" not in item["execute"] or "checkpoint_from" not in evaluation:
                continue
            training = by_path[evaluation["checkpoint_from"]]["configuration"]["train"]["document"]
            if "deployment" not in evaluation['document']:
                raise ExperimentSpecError('checkpoint_from requires a deployed evaluation policy')
            from .workflow_checkpoints import validate_checkpoint_binding
            policy = evaluation.get("component_documents", {}).get("policy", {}).get("document")
            if policy is None:
                policy = self.bundle.load_component(evaluation["document"]["components"]["policy"], "policy")
            try:
                validate_checkpoint_binding(training, policy)
            except (ValueError, RuntimeError) as exc:
                error = ExperimentSpecError(f"{item['path'] or '<root>'} evaluate: {exc}")
                error.node = item["path"]
                raise error from exc
        return {
            **({"target": self.target} if self.target else {}),
            "rollouts": rollouts,
            "schema_version": PLAN_SCHEMA, "spec_schema_version": source.get("schema_version"),
            "source_kind": source.get("kind"),
            "spec": str(spec_path), "spec_hash": spec_hash, "id": root_id,
            "name": raw["name"], "selected_node": selected_path,
            "node_only": bool(node_only), "nodes": nodes, "steps": steps,
            "selected_nodes": sorted(selected),
            "execution": {"mode": "sequential" if workers == 1 else "parallel", "max_workers": workers},
            "reporting": dict(raw["reporting"]),
            "dependency_semantics": "depends_on schedules phases; checkpoint_from binds a finalized training checkpoint and adds its training dependency",
            "side_effects_performed": False,
        }

    def _materialize(self, instance, node_path, phase, configuration):
        # Evaluation deployment accepts only experiments/evaluation YAML;
        # temporary configurations are removed after this run. All bytes are
        # separately snapshotted in the immutable experiment plan.
        parts = ["nodes", *node_path.split("/")] if node_path else ["root"]
        base = self.repository_root / "experiments" / ("training" if phase == "train" else "evaluation") / ".generated" / instance
        target = base.joinpath(*parts[:-1], parts[-1] + ".yaml")
        target.parent.mkdir(parents=True, exist_ok=True)
        document = deepcopy(configuration["document"])
        if phase == "evaluate":
            for kind, component in configuration.get("component_documents", {}).items():
                component_root = self.config_root / _COMPONENT_DIRS[kind] / ".generated" / instance
                component_path = component_root.joinpath(*parts[:-1], parts[-1] + ".yaml")
                component_path.parent.mkdir(parents=True, exist_ok=True)
                component_path.write_text(dumps(component["document"]), encoding="utf-8")
                document["components"][kind] = component_path.relative_to(self.config_root).as_posix()
            if "registry_document" in configuration:
                registry = self.config_root / "resources" / ".generated" / instance
                registry = registry.joinpath(*parts[:-1], parts[-1] + ".yaml")
                registry.parent.mkdir(parents=True, exist_ok=True)
                registry.write_text(dumps(configuration["registry_document"]), encoding="utf-8")
                document["resources"]["registry"] = registry.relative_to(self.config_root).as_posix()
        target.write_text(dumps(document), encoding="utf-8")
        return target

    def _invoke(self, command, env):
        invocation = [str(self.repository_root / "ovlab"), *command, "--json"]
        if self.runner is not None:
            completed = self.runner(invocation, cwd=self.repository_root, env=env,
                                    stdout=subprocess.PIPE, stderr=sys.stderr, text=True, check=False)
        else:
            with self._process_lock:
                if self._cancelled.is_set():
                    raise ExperimentExecutionError("experiment execution was cancelled")
                process = subprocess.Popen(invocation, cwd=self.repository_root, env=env,
                                           stdout=subprocess.PIPE, stderr=sys.stderr, text=True,
                                           start_new_session=True,
                                           pass_fds=(() if self._workflow_lock_fd is None else (self._workflow_lock_fd,)))
                self._active_processes.add(process)
            try:
                try:
                    stdout, _ = process.communicate()
                except BaseException:
                    # Grouped publication runs on the main thread, outside the phase executor.
                    self._cancel_running()
                    process.communicate()
                    raise
                completed = subprocess.CompletedProcess(invocation, process.returncode, stdout)
            finally:
                with self._process_lock:
                    self._active_processes.discard(process)
        try:
            output = json.loads(completed.stdout.strip())
        except (AttributeError, json.JSONDecodeError) as exc:
            raise ExperimentExecutionError(f"{command[0]} command returned no parseable JSON result") from exc
        if completed.returncode != 0 or output.get("status") != "success":
            errors = output.get("errors", [])
            message = "; ".join(str(item.get("message", item)) for item in errors) or f"exit {completed.returncode}"
            if command[:2] == ["train", "run"] and errors and errors[0].get("code") == "training_paused":
                from ovlab_policy_sdk.training_resume import PAUSED_EXIT_CODE, TrainingPaused
                if completed.returncode == PAUSED_EXIT_CODE:
                    raise TrainingPaused(message)
            raise ExperimentExecutionError(f"{' '.join(command[:2])} failed: {message}")
        return output["result"]

    def _cancel_running(self):
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        with self._process_lock:
            for process in tuple(self._active_processes):
                if process.poll() is None:
                    try:
                        relay = self.pause_signal and process.args[1:3] == ["train", "run"]
                        process.send_signal(signal.SIGTERM if relay else signal.SIGINT)
                    except ProcessLookupError:
                        pass

    @with_registry
    def _execute_step(self, instance, node_path, phase, item, runs_root, exports_root):
        record = None
        try:
            configuration = item["configuration"][phase]
            env = dict(
                self.environment, OVLAB_RUNS_ROOT=str(runs_root), OVLAB_EXPORTS_ROOT=str(exports_root),
                OVLAB_EXPERIMENT_ID=instance, OVLAB_EXPERIMENT_NODE=node_path, OVLAB_WORKFLOW_PHASE=phase,
            )
            if phase == "evaluate" and env.get("OVLAB_ROLLOUT_WORKERS"):
                from .workflow_resume import rollout_store
                env["OVLAB_ROLLOUT_STORE"] = str(rollout_store(runs_root / instance, node_path))
            binding = None
            if "checkpoint" in configuration:
                from .workflow_checkpoints import bind_existing_checkpoint
                configuration, binding, overrides = bind_existing_checkpoint(
                    self.repository_root, self.environment, configuration, self.bundle, runs_root)
                env.update(overrides)
            if "checkpoint_from" in configuration:
                from .workflow_checkpoints import bind_checkpoint_input, bind_training_checkpoint
                arguments = (self.repository_root, self.environment, configuration, item.get("_checkpoint_record"))
                options = {"runs_root": runs_root, "experiment_id": instance,
                           "expected_profile": item.get("_checkpoint_training_profile")}
                if phase == "train":
                    configuration, binding = bind_checkpoint_input(*arguments, **options)
                else:
                    configuration, binding, overrides = bind_training_checkpoint(*arguments, bundle=self.bundle, **options)
                    env.update(overrides)
            if binding is not None:
                directory = "training-checkpoint-bindings" if phase == "train" else "checkpoint-bindings"
                binding_path = runs_root / instance / ".experiment" / directory
                parts = ["nodes", *node_path.split("/")] if node_path else ["root"]
                binding_path = binding_path.joinpath(*parts[:-1], parts[-1] + ".json")
                _write_json(binding_path, {"binding": binding, "configuration": configuration})
            if phase == "train":
                generated = self._materialize(instance, node_path, phase, configuration)
                if "quantizer_selection" in configuration:
                    from .training_quantization import WORKFLOW_QUANTIZER, selection_digest
                    env[WORKFLOW_QUANTIZER] = selection_digest(configuration["quantizer_selection"])
                report_config = configuration["document"].get("reporting", {}).get("config") or item["_reporting"]["config"]
                command = ["train", "run", str(generated), "--report-config", report_config]
                if item.get("_resume_run"):
                    command.extend(["--resume-run", item["_resume_run"]])
            else:
                command = ["eval", "run"] if "deployment" in configuration["document"] else ["_native-run"]
            from .workflow_resume import record_receipt, evidence_digest
            record = item.get("_retry_record")
            if record is None:
                with endpoint_port(configuration, env, runs_root):
                    if phase == "evaluate":
                        command.append(str(self._materialize(instance, node_path, phase, configuration)))
                    child = self._invoke(command, env)
                run_path = child.get("host_path") or child.get("run_path")
                if run_path is None and child.get("new_run_paths"):
                    run_path = child["new_run_paths"][0]
                if not isinstance(run_path, str):
                    raise ExperimentExecutionError(f"{node_path or '<root>'} {phase} did not return a run path")
                scope = ExperimentScope(instance, tuple(node_path.split("/")) if node_path else ())
                expected_parent = scope.runs_root(runs_root, phase).resolve()
                if Path(run_path).resolve().parent != expected_parent:
                    raise ExperimentExecutionError(
                        f"{node_path or '<root>'} {phase} returned a run outside {expected_parent}: {run_path}"
                    )
                run_id = Path(run_path).name
                record = {"run_id": run_id, "run_path": run_path, "result": child}
                if binding is not None:
                    record["checkpoint_binding"] = binding
                    if phase == "train":
                        record["bound_training_profile"] = configuration["document"]
                record["evidence_sha256"] = evidence_digest(Path(run_path), phase)
                record_receipt(runs_root / instance, node_path, phase, record)
            else:
                run_id = record["run_id"]
            if phase == "train":
                record["isolated_export"] = self._invoke([
                    "export", "isolated", "--category", "train", "--run", run_id,
                    "--config", report_config,
                ], env)
            elif command[0] == "_native-run":
                reporting = configuration["document"].get("reporting", {})
                record["postprocessing"] = self._invoke([
                    "report", "publish", "--run", run_id, "--config", reporting["config"],
                    "--report-enabled", "true" if reporting.get("enabled", True) else "false",
                ], env)
            record_receipt(runs_root / instance, node_path, phase, record)
            return record
        except BaseException as exc:
            raise _StepFailure(exc, record) from exc

    def _execute_steps(self, plan, result, manifest, export_root, runs_root, exports_root):
        nodes = {item["path"]: item for item in plan["nodes"]}
        _, dependencies = _dependency_graph(plan["nodes"], set(plan["selected_nodes"]))
        order = [(step["node"], step["phase"]) for step in plan["steps"]]
        order_index = {key: index for index, key in enumerate(order)}
        from .workflow_resume import needs_report
        completed = {(node, phase) for node, phase in order
                     if (record := result["nodes"].get(node, {}).get(phase)) is not None
                     and not needs_report(nodes[node]["configuration"][phase], phase, record)}
        pending, active = set(order) - completed, {}
        first_error = None
        workers = plan["execution"]["max_workers"]

        def save(key, record):
            if record is not None:
                node_path, phase = key
                result["nodes"].setdefault(node_path, {})[phase] = record
            _write_json(manifest / "result.json", result)
            self._publish_overview(plan, result, export_root)

        def collect(future, key):
            nonlocal first_error
            try:
                record = future.result()
            except _StepFailure as exc:
                publish(manifest, "step_interrupted" if self._cancelled.is_set() else "step_failed",
                        node=key[0], phase=key[1], message=str(exc.cause))
                result.setdefault("failures", []).append({
                    "node": key[0], "phase": key[1],
                    "type": type(exc.cause).__name__, "message": str(exc.cause),
                })
                save(key, exc.record)
                if first_error is None:
                    first_error = exc.cause
                    self._cancel_running()
            else:
                publish(manifest, "step_finished", node=key[0], phase=key[1], run_id=record.get("run_id"))
                save(key, record)
                completed.add(key)

        self._cancelled.clear()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ovlab-experiment") as executor:
            try:
                while pending or active:
                    if self.pause_signal:
                        raise KeyboardInterrupt("scheduler requested pause")
                    if first_error is None:
                        for key in order:
                            if len(active) >= workers:
                                break
                            if key in pending and dependencies[key].issubset(completed):
                                pending.remove(key)
                                node_path, phase = key
                                item = deepcopy(nodes[node_path])
                                item["_reporting"] = plan["reporting"]
                                prior = result["nodes"].get(node_path, {}).get(phase)
                                if prior is not None:
                                    item["_retry_record"] = deepcopy(prior)
                                elif phase == "train":
                                    item["_resume_run"] = result.get("resume_training", {}).get(node_path)
                                configuration = item["configuration"][phase]
                                if "checkpoint_from" in configuration:
                                    source = configuration["checkpoint_from"]
                                    source_record = result["nodes"][source]["train"]
                                    item["_checkpoint_record"] = deepcopy(source_record)
                                    source_profile = nodes[source]["configuration"]["train"]["document"]
                                    item["_checkpoint_training_profile"] = deepcopy(source_record.get("bound_training_profile", source_profile))
                                publish(manifest, "step_started", node=node_path, phase=phase)
                                future = executor.submit(self._execute_step, result["experiment_id"],
                                                         node_path, phase, item, runs_root, exports_root)
                                active[future] = key
                    if not active:
                        if first_error is not None:
                            raise first_error
                        raise ExperimentExecutionError("experiment scheduler has no runnable phase")
                    finished, _ = wait(active, timeout=0.25, return_when=FIRST_COMPLETED)
                    for future in sorted(finished, key=lambda item: order_index[active[item]]):
                        key = active.pop(future)
                        collect(future, key)
                if first_error is not None:
                    raise first_error
            except BaseException:
                self._cancel_running()
                for future in active:
                    future.cancel()
                for future in tuple(active):
                    if future.cancelled():
                        continue
                    key = active[future]
                    try:
                        collect(future, key)
                    except BaseException:
                        pass
                raise

    def _grouped(self, plan, result, env):
        """Publish comparison reports for each node with multiple child runs."""
        outputs = {phase: {} for phase in _PHASES}
        for phase in _PHASES:
            completed = {path: item[phase]["run_id"] for path, item in result["nodes"].items()
                         if phase in item and item[phase].get("run_id")}
            for node in reversed(plan["nodes"]):
                path = node["path"]
                child_runs = []
                represented_children = 0
                for child in node["children"]:
                    child_path = f"{path}/{child}".strip("/")
                    branch = [run_id for run_path, run_id in completed.items()
                              if run_path == child_path or run_path.startswith(child_path + "/")]
                    represented_children += bool(branch)
                    child_runs.extend(branch)
                child_runs = list(dict.fromkeys(child_runs))
                if represented_children < 2 or len(child_runs) < 2:
                    continue
                group_env = dict(env, OVLAB_EXPERIMENT_NODE=path)
                name = (node["id"] if path else plan["id"]) + "-comparison"
                grouped = self._invoke([
                    "export", "grouped", "--category", phase, "--name", name, "--runs", *child_runs,
                    "--config", plan["reporting"]["config"],
                ], group_env)
                outputs[phase][path] = {"status": "completed", "run_ids": child_runs, "result": grouped}
        return outputs

    def _verify_run(self, path, phase):
        if phase == "train":
            from .training_runs import TrainingRunStore
            data_root = Path(self.environment.get("OVLAB_MODEL_DATA_ROOT", self.environment.get(
                "OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data")))
            return TrainingRunStore(data_root, training_runs_root=path.parent).verify(path.name)
        from ovlab_runner import verify_run
        return verify_run(path)

    @with_registry
    def verify(self, reference: str | Path):
        """Validate a source configuration or check all recorded canonical runs."""
        from .experiment_references import find_experiment
        from .run_references import resolve_run_reference_tree
        source = self._spec_path(reference)
        if source.is_file():
            plan = self.plan(source)
            return {"schema_version": "ovlab.experiment-verification/v1", "status": "verified",
                    "source_type": "configuration", "id": plan["id"], "spec": plan["spec"],
                    "spec_hash": plan["spec_hash"], "nodes": plan["nodes"], "steps": plan["steps"],
                    "side_effects_performed": False}
        data_root = Path(self.environment.get("OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data"))
        runs_root = Path(self.environment.get("OVLAB_RUNS_ROOT", data_root / "runs")).expanduser().resolve()
        experiment = find_experiment(runs_root, str(reference))
        if experiment is None:
            run = resolve_run_reference_tree(runs_root, str(reference))
            phase = "train" if (run.path / "training-plan.json").is_file() else "evaluate"
            checked = self._verify_run(run.path, phase)
            return {"schema_version": "ovlab.experiment-verification/v1", "status": "verified",
                    "source_type": "run", "id": run.run_id, "verified_runs": [checked],
                    "side_effects_performed": False}
        from .workflow_resume import snapshots
        spec, plan, result = snapshots(experiment)
        if (plan.get("schema_version") != PLAN_SCHEMA or result.get("schema_version") != RESULT_SCHEMA or
                plan.get("experiment_id") != experiment.name or result.get("experiment_id") != experiment.name):
            raise ExperimentIntegrityError("experiment metadata identity or specification hash does not match")
        if result.get("plan_sha256") != _spec_hash(plan):
            raise ExperimentIntegrityError("experiment plan digest does not match or is missing")
        if plan.get("spec_hash") != _spec_hash(spec) or result.get("spec_hash") != plan.get("spec_hash"):
            raise ExperimentIntegrityError("experiment specification hash does not match")
        if result.get("status") != "completed":
            raise ExperimentIntegrityError(f"experiment {experiment.name!r} is not completed ({result.get('status', 'unknown')})")
        return self._verify_records(experiment, spec, plan, result, plan.get("steps"))

    def _verify_records(self, experiment, spec, plan, result, steps):
        from .run_references import resolve_run_reference_tree
        runs_root = experiment.parent
        if not isinstance(steps, list) or not steps or not isinstance(result.get("nodes"), dict):
            raise ExperimentIntegrityError("experiment has no valid phase inventory")
        checked, expected = [], set()
        if not isinstance(plan.get('nodes'), list) or any(not isinstance(node, dict) or not isinstance(node.get('path'), str) for node in plan['nodes']):
            raise ExperimentIntegrityError('experiment has an invalid node inventory')
        planned_nodes = {node['path']: node for node in plan['nodes']}
        verified_checkpoints = set()
        training_profiles = {}
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("node"), str) or step.get("phase") not in _PHASES:
                raise ExperimentIntegrityError("invalid phase in experiment plan")
            node, phase = step["node"], step["phase"]
            key = (node, phase)
            if key in expected:
                raise ExperimentIntegrityError("duplicate phase in experiment plan")
            expected.add(key)
            records = result["nodes"].get(node, {})
            record = records.get(phase) if isinstance(records, dict) else None
            if not isinstance(record, dict) or not isinstance(record.get("run_id"), str):
                raise ExperimentIntegrityError(f"missing run for {node or '<root>'} {phase}")
            run_id = record["run_id"]
            if not _SAFE.fullmatch(run_id):
                raise ExperimentIntegrityError("invalid recorded run ID")
            try:
                scope = ExperimentScope(experiment.name, tuple(node.split("/")) if node else ())
                path = scope.runs_root(runs_root, phase) / run_id
                resolved = resolve_run_reference_tree(runs_root, str(path), category=phase)
            except (ValueError, RuntimeError) as exc:
                raise ExperimentIntegrityError(f"invalid or missing run for {node or '<root>'} {phase}: {exc}") from exc
            configured = planned_nodes.get(node, {}).get('configuration', {}).get(phase, {})
            if 'checkpoint_from' in configured or 'checkpoint' in configured:
                from .workflow_checkpoints import bind_checkpoint_input, verify_saved_binding
                proof = record.get('checkpoint_binding')
                parts = ['nodes', *node.split('/')] if node else ['root']
                directory = "training-checkpoint-bindings" if phase == "train" else "checkpoint-bindings"
                binding_file = experiment / ".experiment" / directory
                binding_file = binding_file.joinpath(*parts[:-1], parts[-1] + '.json')
                try:
                    source = configured.get("checkpoint_from")
                    source_profile = training_profiles[source] if source is not None else None
                    if phase == "train":
                        from .workflow_checkpoints import read_binding_snapshot
                        bound, actual = bind_checkpoint_input(
                            self.repository_root, self.environment, configured, result["nodes"][source]["train"],
                            runs_root=runs_root, experiment_id=experiment.name, expected_profile=source_profile)
                        if (proof != actual or read_binding_snapshot(runs_root, binding_file) != {"configuration": bound, "binding": actual}
                                or record.get("bound_training_profile") != bound["document"]):
                            raise ExperimentIntegrityError("training checkpoint input differs from its verified binding")
                        snapshot = json.loads((resolved.path / "training-plan.json").read_text(encoding="utf-8"))
                        if snapshot["scientific"]["profile"] != bound["document"]:
                            raise ExperimentIntegrityError("recorded training run did not use the bound profile")
                        configured = bound
                    else:
                        verify_saved_binding(self.repository_root, self.environment, configured, proof,
                                             result["nodes"], runs_root, experiment.name, binding_file,
                                             verified_checkpoints, source_profile)
                except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
                    raise ExperimentIntegrityError(f'invalid checkpoint binding for {node or "<root>"}: {exc}') from exc
            if phase == "train" and "quantizer_selection" in configured:
                try:
                    snapshot = json.loads((resolved.path / "training-plan.json").read_bytes())
                    actual_selection = snapshot["scientific"]["quantizer"]
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    raise ExperimentIntegrityError("missing quantizer evidence in training plan") from exc
                from .training_quantization import selection_digest
                if selection_digest(actual_selection) != selection_digest(configured["quantizer_selection"]):
                    raise ExperimentIntegrityError("recorded quantizer differs from the workflow plan")
            verification = self._verify_run(resolved.path, phase)
            if verification.get("status") not in {"completed", "verified"}:
                raise ExperimentIntegrityError(f"recorded phase is not completed: {node or '<root>'} {phase}")
            if phase == "train" and "document" in configured:
                training_profiles[node] = configured["document"]
            checked.append({"node": node, "phase": phase, **verification})
        actual = set()
        for node, records in result["nodes"].items():
            if not isinstance(records, dict):
                raise ExperimentIntegrityError("invalid experiment result node")
            actual.update((node, phase) for phase in records)
        if actual != expected:
            raise ExperimentIntegrityError("experiment result phases do not match its plan")
        return {"schema_version": "ovlab.experiment-verification/v1", "status": "verified",
                "source_type": "experiment", "experiment_id": experiment.name,
                "spec_hash": _spec_hash(spec), "verified_runs": checked, "side_effects_performed": False}

    def run(self, spec: str | Path, *, node: str | None = None, node_only=False,
            dry_run=False, sequential=False, max_workers=None, expected_plan_sha256=None):
        plan = self.plan(spec, node=node, node_only=node_only, sequential=sequential, max_workers=max_workers)
        if expected_plan_sha256 and _spec_hash(plan) != expected_plan_sha256:
            raise ExperimentIntegrityError("workflow plan changed since submission")
        if dry_run:
            return plan
        if not plan["steps"]:
            raise ExperimentSpecError("selected experiment contains no executable train/evaluate phases")
        target_environment(self.target, self.environment, admit=True)
        spec_path = Path(plan["spec"])
        spec_snapshot, source_bytes = _read_spec_source(spec_path)
        if _spec_hash(spec_snapshot) != plan["spec_hash"]:
            raise ExperimentSpecError("experiment specification changed during planning; retry the command")
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        instance = f"{plan['id']}_{stamp}_{plan['spec_hash'][:6]}{uuid.uuid4().hex[:4]}"
        data_root = Path(self.environment.get("OVLAB_DATA_ROOT", self.repository_root.parent / "ovlab-data")).expanduser().resolve()
        runs_root = Path(self.environment.get("OVLAB_RUNS_ROOT", data_root / "runs")).expanduser().resolve()
        exports_root = Path(self.environment.get("OVLAB_EXPORTS_ROOT", runs_root.parent / "exports")).expanduser().resolve()
        for global_root in (runs_root, exports_root):
            global_root.mkdir(parents=True, exist_ok=True)
            if global_root.stat().st_uid == os.getuid():
                global_root.chmod(0o2770)
        experiment_root = runs_root / instance
        export_root = exports_root / instance
        experiment_root.mkdir(parents=True, exist_ok=False)
        export_root.mkdir(parents=True, exist_ok=False)
        for root in (experiment_root, export_root):
            root.chmod(0o2770)
            for phase in _PHASES:
                child = root / phase
                child.mkdir(parents=True, exist_ok=True)
                child.chmod(0o2770)
        manifest = experiment_root / ".experiment"
        manifest.mkdir()
        manifest.chmod(0o2770)
        _write_json(manifest / "spec.json", spec_snapshot)
        if spec_path.suffix.lower() in {".yaml", ".yml"}:
            original = manifest / "spec.yaml"
            original.write_bytes(source_bytes)
            original.chmod(0o640)
        from .workflow_resume import workflow_lock
        stored_plan = {**plan, "experiment_id": instance}
        _write_json(manifest / "plan.json", stored_plan)
        result = {
            "schema_version": RESULT_SCHEMA, "experiment_id": instance,
            "spec_hash": plan["spec_hash"], "status": "running", "nodes": {},
            "plan_sha256": _spec_hash(stored_plan), "rollouts": plan["rollouts"],
            "grouped": {}, "runs_root": str(experiment_root), "exports_root": str(export_root),
            "overview": str(export_root / "index.html"),
            "execution": plan["execution"],
        }
        with workflow_lock(self, manifest):
            return self._run_instance(plan, result, manifest, export_root, fresh=True)

    @with_registry
    def resume(self, reference: str | Path, *, dry_run=False, sequential=False, max_workers=None,
               expected_plan_sha256=None):
        """Verify a saved graph and continue its unfinished phases in the same instance."""
        from .workflow_resume import resume_workflow
        return resume_workflow(self, reference, dry_run=dry_run, sequential=sequential, max_workers=max_workers,
                               expected_plan_sha256=expected_plan_sha256)

    def _run_instance(self, plan, result, manifest, export_root, *, fresh=False):
        instance = result["experiment_id"]
        runs_root, exports_root = manifest.parent.parent, export_root.parent
        _write_json(manifest / "result.json", result)
        try:
            publish(manifest, "queued" if fresh else "resumed", runs_root=str(manifest.parent),
                    exports_root=str(export_root))
            print(f"Experiment {instance}\nRuns {manifest.parent}\nReports {export_root}", file=sys.stderr, flush=True)
            if fresh and self.on_created is not None:
                self.on_created(instance)
            self._publish_overview(plan, result, export_root)
            self._execute_steps(plan, result, manifest, export_root, runs_root, exports_root)
            result["grouped"] = self._grouped(plan, result, dict(
                self.environment, OVLAB_RUNS_ROOT=str(runs_root), OVLAB_EXPORTS_ROOT=str(exports_root),
                OVLAB_EXPERIMENT_ID=instance,
            ))
            result["status"] = "completed"
            _write_json(manifest / "result.json", result)
            self._publish_overview(plan, result, export_root)
            publish(manifest, "finished")
            return result
        except BaseException as exc:
            from ovlab_policy_sdk.training_resume import TrainingPaused
            result["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, TrainingPaused)) else "failed"
            result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            _write_json(manifest / "result.json", result)
            publish(manifest, result["status"], message=str(exc))
            try:
                self._publish_overview(plan, result, export_root)
            except Exception as report_exc:
                result["overview_failure"] = {"type": type(report_exc).__name__, "message": str(report_exc)}
                _write_json(manifest / "result.json", result)
            raise
        finally:
            # Profiles and patched components are temporary execution inputs;
            # their exact resolved documents remain in plan.json and each run.
            for section in ("experiments/training", "experiments/evaluation", "benchmarks", "policies", "metrics", "protocols", "artifacts", "resources"):
                generated_root = (self.repository_root if section.startswith("experiments/") else self.config_root) / section / ".generated" / instance
                if generated_root.is_dir():
                    shutil.rmtree(generated_root)
                    try:
                        generated_root.parent.rmdir()
                    except OSError:
                        pass
