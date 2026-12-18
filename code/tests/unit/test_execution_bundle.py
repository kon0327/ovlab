"""Prepared controls and catalog pins are verified before any workload starts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ovlab_benchctl.execution_bundle import _load_bundle
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigReferenceError


def bundle(tmp_path):
    runtime = tmp_path / 'runtime'
    (runtime / 'configs').mkdir(parents=True)
    source = runtime / 'configs/eval.yaml'
    source.write_text('frozen control')
    catalog = {'schema_version': 'ovlab.execution-artifacts/v1', 'engine': 'apptainer',
               'executable': 'apptainer', 'network': 'host', 'images': {}, 'aliases': {}}
    payload = json.dumps(catalog).encode()
    (tmp_path / 'execution-artifacts.json').write_bytes(payload)
    document = {'schema_version': 'ovlab.execution-bundle/v1', 'config': 'eval.yaml', 'environment': {},
                'catalog_sha256': hashlib.sha256(payload).hexdigest(),
                'files': [{'path': 'configs/eval.yaml', 'size': source.stat().st_size,
                           'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}]}
    manifest = tmp_path / 'execution-bundle.json'
    manifest.write_text(json.dumps(document))
    return source, hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_control_pin_is_independent_of_the_catalog(tmp_path):
    source, sha = bundle(tmp_path)
    assert _load_bundle(tmp_path, sha)['config'] == 'eval.yaml'
    source.write_text('changed control')
    with pytest.raises(ConfigCompatibilityError, match='file changed'):
        _load_bundle(tmp_path, sha)


def test_bundle_rejects_replaced_catalog_and_source_symlink(tmp_path):
    source, sha = bundle(tmp_path)
    source.unlink()
    source.symlink_to('/etc/hostname')
    with pytest.raises(ConfigReferenceError, match='symlink'):
        _load_bundle(tmp_path, sha)
    source.unlink()
    source.write_text('frozen control')
    (tmp_path / 'execution-artifacts.json').write_text('{}')
    with pytest.raises(ConfigCompatibilityError, match='catalog differs'):
        _load_bundle(tmp_path, sha)


def test_bundle_requires_explicit_independent_pin(tmp_path):
    bundle(tmp_path)
    with pytest.raises(ConfigCompatibilityError, match='bundle differs'):
        _load_bundle(tmp_path, 'a' * 64)


def test_portable_preparation_rejects_host_absolute_sif_bindings(tmp_path, monkeypatch):
    from ovlab_benchctl.execution_bundle import prepare_evaluation_bundle
    from ovlab_benchctl.evaluation_plan import EvaluationPlanner
    monkeypatch.setattr(EvaluationPlanner, 'plan', lambda *args, **kwargs: SimpleNamespace(
        backend='engines', execution={'policy': {'engine': 'apptainer', 'artifact': '/host-only/policy.sif'}}))
    with pytest.raises(ConfigCompatibilityError, match='catalog-managed SIFs'):
        prepare_evaluation_bundle(tmp_path, 'eval.yaml', tmp_path / 'packet', environment={}, dry_run=True)
    assert not (tmp_path / 'packet').exists()


def test_portable_execution_respects_the_resolved_backend(tmp_path, monkeypatch):
    from ovlab_benchctl.evaluation_execution import EngineEvaluation
    from ovlab_benchctl.evaluation_plan import EvaluationPlanner
    from ovlab_benchctl.execution_bundle import execute_evaluation_bundle

    _, sha = bundle(tmp_path)
    plan = SimpleNamespace(backend='compose')
    monkeypatch.setattr(EvaluationPlanner, 'plan', lambda *args, **kwargs: plan)
    monkeypatch.setattr(EngineEvaluation, 'run', lambda self, received, *, dry_run: received)
    with pytest.raises(ConfigCompatibilityError, match='deployment.backend: engines'):
        execute_evaluation_bundle(tmp_path, sha, environment={}, dry_run=True)
    plan.backend = 'engines'
    assert execute_evaluation_bundle(tmp_path, sha, environment={}, dry_run=True) is plan
