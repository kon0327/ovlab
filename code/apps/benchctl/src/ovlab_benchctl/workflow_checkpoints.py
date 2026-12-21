"""Verified handoff from workflow training evidence to evaluation resources."""

from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from ovlab_core.experiment_scope import ExperimentScope

from .checkpointing import (
    CheckpointResolutionError, CheckpointSpec, checkpoint_spec_from_snapshot,
    default_global_cache, resolve_finalized_training_checkpoint, verify_checkpoint,
)
from .errors import ConfigCompatibilityError
from .schema import validate
from ovlab_core.artifact_identity import atomic_json, canonical_json, sha256_file
from .training_runs import CheckpointBundleStore, TrainingRunStore


def validate_checkpoint_binding(training, policy):
    from .training_plugins import backend_for_profile
    return backend_for_profile(training).validate_checkpoint_binding(training, policy)


def prepare_dense_checkpoint(resolved, checkpoint, model_data_root, environment, **options):
    from .training_plugins import backend_for_checkpoint
    return backend_for_checkpoint(checkpoint).prepare_dense_checkpoint(
        resolved, checkpoint, model_data_root, environment, **options)


def bind_training_checkpoint(repository_root, environment, configuration, record, *, runs_root, experiment_id,
                             bundle, expected_profile, runner=subprocess.run):
    from .training_plugins import backend_for_profile
    return backend_for_profile(expected_profile, repository_root).bind_training_checkpoint(
        repository_root, environment, configuration, record, runs_root=runs_root,
        experiment_id=experiment_id, bundle=bundle, expected_profile=expected_profile,
        runner=runner, prepare=prepare_dense_checkpoint)


def _data_root(repository_root, environment):
    return Path(environment.get('OVLAB_MODEL_DATA_ROOT', environment.get(
        'OVLAB_DATA_ROOT', repository_root.parent / 'ovlab-data'))).expanduser().resolve()


def existing_source(repository_root, environment, configuration):
    """Pin a finalized checkpoint and the producing training receipt without preparing weights."""
    from .run_references import resolve_run_reference_tree
    data = _data_root(repository_root, environment)
    runs = Path(environment.get("OVLAB_RUNS_ROOT", Path(environment.get(
        "OVLAB_DATA_ROOT", repository_root.parent / "ovlab-data")) / "runs")).expanduser().resolve()
    checkpoint_id = configuration["checkpoint"]
    store = CheckpointBundleStore(data)
    store.verify(checkpoint_id)
    bundle = store.inspect(checkpoint_id)
    checkpoint = bundle["checkpoint"]
    run_id = checkpoint["training_run_id"]
    if (checkpoint.get("checkpoint_id") != checkpoint_id or not isinstance(run_id, str)
            or run_id in {".", ".."} or Path(run_id).parts != (run_id,)):
        raise CheckpointResolutionError("invalid checkpoint or source training identity")
    run = resolve_run_reference_tree(runs, run_id, category="train")
    training = TrainingRunStore(data, training_runs_root=run.path.parent)
    training.verify(run_id)
    saved = training.inspect(run_id)
    profile = saved["plan"]["scientific"]["profile"]
    if (run.run_id != run_id or saved["result"].get("status") != "completed"
            or saved["result"].get("checkpoint_id") != checkpoint_id
            or checkpoint.get("planned_peft") != profile["training"].get("peft")):
        raise CheckpointResolutionError("checkpoint differs from its finalized training run")
    if "deployment" not in configuration["document"]:
        raise ConfigCompatibilityError("checkpoint requires a deployed evaluation policy")
    validate_checkpoint_binding(profile, configuration["component_documents"]["policy"]["document"])
    scope = ExperimentScope.from_run_path(runs, run.path, "train")
    source = {"experiment_id": scope.experiment_id if scope else None,
              "node": scope.node_path if scope else "", "run_id": run_id,
              "checkpoint_manifest_sha256": sha256_file(Path(bundle["host_path"]) / "manifest.json"),
              "training_profile_sha256": hashlib.sha256(canonical_json(profile)).hexdigest()}
    if "checkpoint_source" in configuration and source != configuration["checkpoint_source"]:
        raise CheckpointResolutionError("checkpoint source differs from the workflow plan")
    return source, profile, run.path


def bind_existing_checkpoint(repository_root, environment, configuration, bundle, runs_root):
    source, profile, path = existing_source(repository_root, environment, configuration)
    # The trainer addresses evidence by <root>/<experiment>/train/<node>/<run>.
    # Older standalone runs use <runs>/train/<run> without an experiment level.
    experiment = source["experiment_id"]
    record = {"run_id": source["run_id"], "run_path": str(path)}
    bound, proof, overrides = bind_training_checkpoint(
        repository_root, environment, {**configuration, "checkpoint_from": source["node"]}, record,
        runs_root=runs_root if experiment else runs_root.parent, experiment_id=experiment or runs_root.name,
        bundle=bundle, expected_profile=profile)
    if (proof["checkpoint_id"] != configuration["checkpoint"]
            or proof["checkpoint_manifest_sha256"] != source["checkpoint_manifest_sha256"]):
        raise CheckpointResolutionError("checkpoint changed during binding")
    bound.pop("checkpoint_from")
    proof["configuration_sha256"] = hashlib.sha256(canonical_json(bound)).hexdigest()
    return bound, proof, overrides


def bind_checkpoint_input(repository_root, environment, configuration, record, *, runs_root, experiment_id,
                          expected_profile):
    """Resolve the scheduled source run and give its verified output to the consumer."""
    from .run_references import resolve_run_reference_tree
    from .training_plugins import backend_for_profile
    from .training_profiles import TrainingProfile

    source = configuration["checkpoint_from"]
    run_id = record.get("run_id") if isinstance(record, dict) else None
    if not isinstance(run_id, str) or Path(run_id).parts != (run_id,) or run_id in {".", ".."}:
        raise CheckpointResolutionError("checkpoint input has no completed source training run")
    scope = ExperimentScope(experiment_id, tuple(source.split("/")) if source else ())
    parent = scope.runs_root(runs_root, "train")
    run = resolve_run_reference_tree(runs_root, str(parent / run_id), category="train")
    if run.path.parent != parent:
        raise CheckpointResolutionError("checkpoint source run is outside its workflow node")
    data_root = _data_root(repository_root, environment)
    runs = TrainingRunStore(data_root, training_runs_root=parent)
    runs.verify(run.path.name)
    training = runs.inspect(run.path.name)
    profile = training["plan"]["scientific"]["profile"]
    result = training["result"]
    if profile != expected_profile or result.get("status") != "completed" or not result.get("checkpoint_id"):
        raise CheckpointResolutionError("source training did not finalize a checkpoint for the planned profile")
    store = CheckpointBundleStore(data_root)
    checkpoint_id = result["checkpoint_id"]
    store.verify(checkpoint_id)
    inspection = store.inspect(checkpoint_id)
    consumer = configuration["document"]
    backend = backend_for_profile(consumer, repository_root)
    backend.validate_checkpoint_input(consumer, profile)
    document = TrainingProfile.from_document(backend.bind_checkpoint_input(consumer, inspection["checkpoint"])).as_dict()
    bound = {**configuration, "document": document}
    proof = {
        "source_node": source, "source_run_id": run.path.name, "checkpoint_id": checkpoint_id,
        "checkpoint_manifest_sha256": sha256_file(Path(inspection["host_path"]) / "manifest.json"),
        "training_profile_sha256": hashlib.sha256(canonical_json(profile)).hexdigest(),
        "configuration_sha256": hashlib.sha256(canonical_json(bound)).hexdigest(),
    }
    return bound, proof


def read_binding_snapshot(runs_root, binding_file):
    current = runs_root
    for part in binding_file.relative_to(runs_root).parts:
        current = current / part
        if current.is_symlink():
            raise CheckpointResolutionError('checkpoint binding snapshot contains a symbolic link')
    if not binding_file.is_file():
        raise CheckpointResolutionError('checkpoint binding snapshot is unavailable')
    return json.loads(binding_file.read_text())


def verify_saved_binding(repository_root, environment, configured, proof, nodes, runs_root,
                         experiment_id, binding_file, verified_checkpoints, planned_training_profile):
    """Check persisted handoff identity against canonical training and checkpoint evidence."""
    existing = configured.get("checkpoint_source")
    expected_node = existing["node"] if existing else configured["checkpoint_from"]
    if not isinstance(proof, dict) or proof.get('source_node') != expected_node:
        raise CheckpointResolutionError('missing or incorrect source checkpoint binding')
    saved = read_binding_snapshot(runs_root, binding_file)
    configuration = saved.get('configuration')
    if (not isinstance(configuration, dict) or configuration.get('checkpoint_from') != configured.get('checkpoint_from') or
            saved.get('binding') != proof or hashlib.sha256(canonical_json(configuration)).hexdigest() != proof.get('configuration_sha256')):
        raise CheckpointResolutionError('bound configuration snapshot differs from its recorded identity')
    if existing:
        existing_source(repository_root, environment, configured)
        if (configuration.get("checkpoint_source") != existing or configuration.get("checkpoint") != configured["checkpoint"]
                or proof.get("checkpoint_id") != configured["checkpoint"] or proof.get("source_run_id") != existing["run_id"]
                or any(proof.get(key) != existing[key] for key in ("checkpoint_manifest_sha256", "training_profile_sha256"))):
            raise CheckpointResolutionError("bound checkpoint differs from the planned source")
        store = CheckpointBundleStore(_data_root(repository_root, environment))
        verified_checkpoints.add(configured["checkpoint"])
        _verify_artifacts(store.inspect(configured["checkpoint"]), proof)
        return
    source = nodes[proof['source_node']]['train']
    if source['run_id'] != proof.get('source_run_id'):
        raise CheckpointResolutionError('evaluation refers to another training run')
    scope = ExperimentScope(experiment_id, tuple(proof['source_node'].split('/')) if proof['source_node'] else ())
    data_root = _data_root(repository_root, environment)
    from .run_references import resolve_run_reference_tree
    resolve_run_reference_tree(runs_root, str(scope.runs_root(runs_root, 'train') / source['run_id']), category='train')
    training = TrainingRunStore(data_root, training_runs_root=scope.runs_root(runs_root, 'train')).inspect(source['run_id'])
    profile = training['plan']['scientific']['profile']
    if profile != planned_training_profile or hashlib.sha256(canonical_json(profile)).hexdigest() != proof.get('training_profile_sha256'):
        raise CheckpointResolutionError('source training profile differs from the experiment binding')
    if training['result'].get('status') != 'completed' or training['result'].get('checkpoint_id') != proof.get('checkpoint_id'):
        raise CheckpointResolutionError('evaluation checkpoint differs from the source training result')
    store = CheckpointBundleStore(data_root)
    if proof['checkpoint_id'] not in verified_checkpoints:
        store.verify(proof['checkpoint_id'])
        verified_checkpoints.add(proof['checkpoint_id'])
    inspection = store.inspect(proof['checkpoint_id'])
    if sha256_file(Path(inspection['host_path']) / 'manifest.json') != proof.get('checkpoint_manifest_sha256'):
        raise CheckpointResolutionError('source checkpoint manifest identity changed')
    _verify_artifacts(inspection, proof)


def _verify_artifacts(inspection, proof):
    artifact_files = proof.get('artifact_files')
    if artifact_files is not None:
        published = {entry['path']: entry['sha256'] for entry in inspection['manifest']['files']}
        if (not isinstance(artifact_files, dict) or not artifact_files
                or any(published.get(name) != digest for name, digest in artifact_files.items())):
            raise CheckpointResolutionError('bound artifact files differ from the finalized checkpoint')
