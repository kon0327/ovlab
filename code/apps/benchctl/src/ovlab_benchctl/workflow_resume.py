"""Reconcile durable per-phase receipts with the saved experiment DAG."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

from ovlab_core.experiment_scope import ExperimentScope

from .experiment_references import find_experiment
from .workflow_plan import (
    PLAN_SCHEMA, RESULT_SCHEMA, ExperimentExecutionError, ExperimentIntegrityError,
    ExperimentSpecError, _COMPONENTS, _MAX_WORKERS, _SAFE, _dependency_graph,
    _object_pairs, _spec_hash, _topological_steps, _write_json,
)


@contextmanager
def workflow_lock(workflow, manifest: Path):
    # Lock the directory itself, so dry runs do not even create a lock file.
    # A running child inherits the open file description if its parent dies.
    fd = os.open(manifest, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ExperimentExecutionError(f"experiment is already running: {manifest.parent.name}") from exc
        workflow._workflow_lock_fd = fd
        try:
            yield
        finally:
            workflow._workflow_lock_fd = None
    finally:
        os.close(fd)


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ExperimentIntegrityError(f"experiment metadata is unavailable or a symbolic link: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object_pairs)
    except (OSError, ValueError, ExperimentSpecError) as exc:
        raise ExperimentIntegrityError(f"cannot read experiment metadata: {path}") from exc
    if not isinstance(document, dict):
        raise ExperimentIntegrityError(f"experiment metadata must be an object: {path}")
    return document


def snapshots(experiment):
    spec, plan, result = (_read(experiment / ".experiment" / (name + ".json"))
                          for name in ("spec", "plan", "result"))
    if "migration_only" in plan:
        raise ExperimentIntegrityError("migration-only plans cannot verify or resume a workflow")
    return spec, plan, result


def evidence_digest(path, phase):
    marker = path / ("manifest.json" if phase == "train" else "manifest.completed.json")
    if marker.is_symlink() or not marker.is_file():
        return None
    return hashlib.sha256(marker.read_bytes()).hexdigest()


def _receipt_path(experiment, node, phase):
    root = experiment / ".experiment" / "receipts"
    if root.is_symlink():
        raise ExperimentIntegrityError("symbolic link in experiment receipts")
    return root / f"{phase}-{_spec_hash(node)}.json"


def record_receipt(experiment, node, phase, record):
    """Persist the workload before reporting and before the scheduler collects its future."""
    _write_json(_receipt_path(experiment, node, phase), record)


def needs_report(configuration, phase, record):
    if phase == "train":
        return "isolated_export" not in record
    return "deployment" not in configuration["document"] and "postprocessing" not in record


def rollout_settings(env, *, original=None, previous=None):
    """Shard boundaries are immutable. The worker count is placement only."""
    if original is not None and (not isinstance(original, dict) or not isinstance(previous, dict)):
        raise ExperimentIntegrityError("invalid saved rollout settings")
    saved = previous if original is not None else {}
    workers = env.get("OVLAB_ROLLOUT_WORKERS", saved.get("workers"))
    size = env.get("OVLAB_ROLLOUT_BLOCK_SIZE", saved.get("block_size"))
    if workers is None:
        if size is not None:
            raise ExperimentSpecError("rollout block size requires rollout workers")
        settings = {}
    else:
        try:
            settings = {"workers": int(workers), "block_size": 1 if size is None else int(size)}
        except (ValueError, TypeError) as exc:
            raise ExperimentSpecError("rollout workers and block size must be integers") from exc
        if settings["workers"] > 64:
            raise ExperimentSpecError("rollout workers must not exceed 64")
        if min(settings.values()) < 1:
            raise ExperimentSpecError("rollout workers and block size must be positive")
    if original is not None and settings.get("block_size") != original.get("block_size"):
        raise ExperimentSpecError("cannot change rollout sharding or block size on resume")
    return settings


def rollout_store(experiment, node):
    path = experiment / ".experiment" / "rollouts" / ("node-" + hashlib.sha256(node.encode()).hexdigest()[:16])
    if path.resolve() != path:
        raise ExperimentIntegrityError(f"symbolic link in rollout store: {path}")
    return path


def _check_evaluation_reentry(experiment, node, parent, rollouts):
    """Only the rollout coordinator can safely re-enter a published run without a graph receipt."""
    published = [marker.parent for marker in parent.glob("*/manifest.completed.json")]
    if not published:
        return
    if rollouts and len(published) == 1:
        from ovlab_runner.artifacts.layout import run_key
        state = _read(rollout_store(experiment, node) / "state.json")
        run_id = state.get("run_id")
        if (isinstance(run_id, str) and run_id and not published[0].is_symlink() and
                run_key(run_id) == published[0].name and state.get("block_size") == rollouts["block_size"]):
            # coordinate() binds the full plan and verifies the canonical inventory before publication.
            return
    raise ExperimentIntegrityError(f"completed evaluation has no workflow receipt, refusing to duplicate: {parent}")


def _check_references(workflow, configuration):
    if "checkpoint" in configuration:
        from .workflow_checkpoints import existing_source
        existing_source(workflow.repository_root, workflow.environment, configuration)
    document = configuration["document"]
    for key, digest in configuration["reference_hashes"].items():
        if key == "registry":
            current = workflow.bundle.load_component(document["resources"]["registry"], "resource_registry")
        else:
            current = workflow.bundle.load_component(
                document["components"][key], _COMPONENTS[key], validate_document=False)
        if _spec_hash(current) != digest:
            raise ExperimentIntegrityError(f"evaluation {key} has changed since planning")


def _periodic_run(workflow, scope, path, profile):
    """Select only a run owned by this exact step. Deployment checks the full plan and image."""
    from ovlab_policy_sdk.training_resume import periodic_recovery_options

    if not path.is_dir():
        return None
    candidates = []
    for child in path.iterdir():
        if child.is_symlink():
            raise ExperimentIntegrityError(f"symbolic link in training scope: {child}")
        if not child.is_dir():
            continue
        if not (child / "training-plan.json").exists():
            if (child / "result.json").exists() or (child / "manifest.json").exists():
                raise ExperimentIntegrityError(f"unidentified training run without training-plan.json: {child}")
            continue  # Subdirectories may be scopes for descendant nodes.
        plan = _read(child / "training-plan.json")
        provenance = _read(child / "provenance.json")
        expected = {"experiment_id": scope.experiment_id, "node_path": scope.node_path}
        if (not _SAFE.fullmatch(child.name) or provenance.get("run_id") != child.name or
                provenance.get("experiment_scope") != expected or plan["scientific"]["profile"] != profile):
            raise ExperimentIntegrityError(f"training identity differs from experiment plan: {child}")
        periodic = periodic_recovery_options(plan) is not None
        result_path = child / "result.json"
        status = _read(result_path).get("status") if result_path.exists() else None
        sealed = (child / "manifest.json").is_file()
        if status == "completed" or sealed:
            if not sealed or status != "completed":
                raise ExperimentIntegrityError(f"incomplete training finalization without matching result and manifest: {child}")
            if not periodic:
                raise ExperimentIntegrityError(
                    f"completed non-periodic training has no workflow receipt, refusing to retrain: {child}")
            # --resume-run verifies the plan and republishes only the report for a sealed run.
            workflow._verify_run(child, "train")
        if periodic:
            candidates.append(child.name)
    if len(candidates) > 1:
        raise ExperimentIntegrityError(f"ambiguous periodic training runs for {scope.node_path or '<root>'}")
    return candidates[0] if candidates else None


def _receipt(experiment, node, phase, records, parent):
    path = _receipt_path(experiment, node, phase)
    if phase not in records and not path.exists() and not path.is_symlink():
        return None
    receipt = _read(path)
    if phase in records and records[phase] != receipt:
        # A retry may have published the report immediately before a second crash.
        report = "isolated_export" if phase == "train" else "postprocessing"
        if report not in receipt or records[phase] != {k: v for k, v in receipt.items() if k != report}:
            raise ExperimentIntegrityError(f"result differs from phase receipt: {node} {phase}")
    run_id = receipt.get("run_id")
    if not isinstance(run_id, str) or not _SAFE.fullmatch(run_id):
        raise ExperimentIntegrityError("invalid run ID in phase receipt")
    run = parent / run_id
    if (run.is_symlink() or str(run) != receipt.get("run_path") or not receipt.get("evidence_sha256") or
            receipt["evidence_sha256"] != evidence_digest(run, phase)):
        raise ExperimentIntegrityError(f"run evidence differs from phase receipt: {node} {phase}")
    return receipt


def _reconcile(workflow, experiment, spec, plan, result):
    selected = set(plan["selected_nodes"])
    if not plan["steps"] or plan["steps"] != _topological_steps(plan["nodes"], selected):
        raise ExperimentIntegrityError("saved steps differ from the experiment graph")
    tasks, dependencies = _dependency_graph(plan["nodes"], selected)
    if not isinstance(result["nodes"], dict) or any(
        not isinstance(records, dict) or not records or any((node, phase) not in tasks for phase in records)
        for node, records in result["nodes"].items()
    ):
        raise ExperimentIntegrityError("invalid saved experiment result nodes")
    verified, pending, completed, training = [], [], set(), {}
    for step in plan["steps"]:
        node, phase = key = (step["node"], step["phase"])
        scope = ExperimentScope(experiment.name, tuple(node.split("/")) if node else ())
        parent = scope.runs_root(experiment.parent, phase)
        if parent.resolve() != parent:
            raise ExperimentIntegrityError(f"symbolic link in experiment scope: {parent}")
        config = tasks[key][0]["configuration"][phase]
        receipt = _receipt(experiment, node, phase, result["nodes"].get(node, {}), parent)
        if receipt is not None:
            if not dependencies[key].issubset(completed):
                raise ExperimentIntegrityError("recorded phase has unfinished dependencies")
            result["nodes"].setdefault(node, {})[phase] = receipt
            verified.append(step)
            if not needs_report(config, phase, receipt):
                completed.add(key)
                continue
        elif phase == "evaluate":
            _check_evaluation_reentry(experiment, node, parent, plan["rollouts"])
            _check_references(workflow, config)
        pending.append(step)
    if verified:
        workflow._verify_records(experiment, spec, plan, result, verified)
    for step in pending:
        node = step["node"]
        if step["phase"] != "train" or "train" in result["nodes"].get(node, {}):
            continue
        config = tasks[node, "train"][0]["configuration"]["train"]
        scope = ExperimentScope(experiment.name, tuple(node.split("/")) if node else ())
        path = scope.runs_root(experiment.parent, "train")
        if "checkpoint_from" in config and path.is_dir() and any(path.glob("*/training-plan.json")):
            from .workflow_checkpoints import bind_checkpoint_input
            source = config["checkpoint_from"]
            prior = result["nodes"][source]["train"]
            profile = tasks[source, "train"][0]["configuration"]["train"]["document"]
            config, _ = bind_checkpoint_input(
                workflow.repository_root, workflow.environment, config, prior,
                runs_root=experiment.parent, experiment_id=experiment.name,
                expected_profile=prior.get("bound_training_profile", profile))
        candidate = _periodic_run(workflow, scope, path, config["document"])
        if candidate:
            training[node] = candidate
    if result["status"] == "completed" and pending:
        raise ExperimentIntegrityError("completed experiment contains unfinished phases")
    return verified, pending, training


def resume_workflow(workflow, reference, *, dry_run, sequential, max_workers, expected_plan_sha256):
    if sequential and max_workers is not None:
        raise ExperimentSpecError("--sequential and --max-workers cannot be combined")
    env = workflow.environment
    data = Path(env.get("OVLAB_DATA_ROOT", workflow.repository_root.parent / "ovlab-data"))
    runs = Path(env.get("OVLAB_RUNS_ROOT", data / "runs")).expanduser().resolve()
    exports = Path(env.get("OVLAB_EXPORTS_ROOT", runs.parent / "exports")).expanduser().resolve()
    experiment = find_experiment(runs, str(reference))
    if experiment is None:
        raise ExperimentSpecError(f"unknown experiment: {reference}")
    manifest = experiment / ".experiment"
    export = exports / experiment.name
    with workflow_lock(workflow, manifest):
        spec, plan, result = snapshots(experiment)
        source_digest = _spec_hash({k: v for k, v in plan.items() if k != "experiment_id"})
        if expected_plan_sha256 and source_digest != expected_plan_sha256:
            raise ExperimentIntegrityError("saved workflow differs from submitted graph")
        if "plan_sha256" not in result or "rollouts" not in plan:
            raise ExperimentIntegrityError(
                "cannot safely resume a legacy or incomplete experiment without plan digest and rollout settings")
        if (plan.get("schema_version") != PLAN_SCHEMA or result.get("schema_version") != RESULT_SCHEMA or
                plan.get("experiment_id") != experiment.name or result.get("experiment_id") != experiment.name or
                plan.get("spec_hash") != _spec_hash(spec) or
                result.get("spec_hash") != plan["spec_hash"] or result.get("plan_sha256") != _spec_hash(plan) or
                result.get("status") not in ("running", "failed", "interrupted", "completed") or
                result.get("runs_root") != str(experiment) or result.get("exports_root") != str(export) or
                export.is_symlink() or not export.is_dir()):
            raise ExperimentIntegrityError("experiment identity, plan digest, status or roots do not match")
        try:
            rollouts = rollout_settings(env, original=plan["rollouts"], previous=result["rollouts"])
            verified, pending, training = _reconcile(workflow, experiment, spec, plan, result)
            workers = 1 if sequential else (result["execution"]["max_workers"] if max_workers is None else max_workers)
        except ExperimentSpecError:
            raise
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ExperimentIntegrityError(f"invalid experiment snapshot: {exc}") from exc
        if type(workers) is not int or not 1 <= workers <= _MAX_WORKERS:
            raise ExperimentSpecError(f"max workers must be between 1 and {_MAX_WORKERS}")
        plan["execution"] = {"mode": "sequential" if workers == 1 else "parallel", "max_workers": workers}
        plan["rollouts"] = rollouts
        if dry_run:
            return {**plan, "side_effects_performed": False, "verified_steps": verified,
                    "pending_steps": pending, "resume_training": training, "source_plan_sha256": source_digest}
        if result["status"] == "completed":
            return result
        from .workflow_targets import resolve_target, target_environment
        target = resolve_target(workflow.repository_root, plan["target"]) if "target" in plan else None
        placement = target_environment(target, env, admit=bool(pending))
        previous = {key: result.pop(key) for key in ("status", "failure", "failures", "overview_failure",
                                                     "execution", "rollouts", "resume_training") if key in result}
        result.setdefault("previous_attempts", []).append(previous)
        result.update(status="running", execution=plan["execution"], resume_training=training, grouped={})
        result["rollouts"] = rollouts
        workflow.environment = placement
        if rollouts:
            workflow.environment = dict(placement, OVLAB_ROLLOUT_WORKERS=str(rollouts["workers"]),
                                        OVLAB_ROLLOUT_BLOCK_SIZE=str(rollouts["block_size"]))
        try:
            return workflow._run_instance(plan, result, manifest, export)
        finally:
            workflow.environment = env
