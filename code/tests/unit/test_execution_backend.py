"""Placement must preserve scientific identity and respect service ownership."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
from ovlab_execution_sdk import ExecutionCompatibilityError, RuntimeRequirements
from ovlab_benchctl.execution_backend import negotiate_policy, policy_process, wire_policy_services

ROOT = Path(__file__).resolve().parents[3]


def services():
    return {'services': {name: {'environment': {'OVLAB_MOUNT_CONTRACT': 'configs-ro,rpc-rw'},
        'volumes': ['rpc-policy:/run/ovlab'], 'network_mode': 'none',
        'command': [], 'healthcheck': {}, 'depends_on': {'policy': {}}}
        for name in ('policy', 'benchmark')}, 'volumes': {'rpc-policy': {}}}


def binding(engine='external'):
    return {'engine': engine, 'endpoint': {'transport': 'tcp', 'host': '127.0.0.1', 'port': 8123}}


def test_external_placement_removes_only_owned_policy_and_records_host_network():
    result = wire_policy_services(services(), 'policy', 'benchmark', binding(), RuntimeRequirements(), RuntimeRequirements())
    assert set(result['services']) == {'benchmark'}
    benchmark = result['services']['benchmark']
    assert 'depends_on' not in benchmark and benchmark['volumes'] == []
    assert benchmark['network_mode'] == 'host'
    assert 'network-none' not in benchmark['environment']['OVLAB_OFFLINE_MODE']
    assert json.loads(benchmark['environment']['OVLAB_POLICY_ENDPOINT'])['port'] == 8123


def test_rejects_unsatisfied_transport_and_isolation_for_each_role():
    with pytest.raises(ExecutionCompatibilityError, match='transport'):
        negotiate_policy(binding(), RuntimeRequirements(transports=('unix',)))
    with pytest.raises(ExecutionCompatibilityError, match='network'):
        wire_policy_services(services(), 'policy', 'benchmark', binding(), RuntimeRequirements(), RuntimeRequirements(network_isolation=True))
    with pytest.raises(ExecutionCompatibilityError, match='read_only'):
        negotiate_policy(binding(), RuntimeRequirements(read_only_root=True))


def test_external_cleanup_never_starts_or_stops_a_process(monkeypatch):
    import ovlab_benchctl.execution_backend as backend
    calls = []
    monkeypatch.setattr(backend, 'check_endpoint', lambda endpoint: calls.append(endpoint.port))
    def forbidden(*args, **kwargs):
        pytest.fail('must not own the external process')
    with pytest.raises(RuntimeError, match='benchmark failure'):
        with policy_process(binding(), popen=forbidden):
            raise RuntimeError('benchmark failure')
    assert calls == [8123]


@pytest.fixture
def cpu_root(tmp_path):
    for name in ('policy-plugin', 'benchmark-plugin'):
        shutil.copytree(ROOT / 'examples' / name, tmp_path / 'examples' / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
    shutil.copytree(ROOT / 'config', tmp_path / 'config')
    registry = json.loads((ROOT / 'examples/benchmark-plugin/registry.json').read_text())
    for name in ('metrics-standard', 'reports-standard'):
        registry['projects'][name]['source']['path'] = str(ROOT / 'modules' / name)
    (tmp_path / 'plugins').mkdir()
    (tmp_path / 'plugins/registry.json').write_text(json.dumps(registry))
    from helpers.example_plugins import isolated_example_plugins
    with isolated_example_plugins():
        yield tmp_path


def test_policy_identity_ignores_placement_but_binds_weights_and_plugin_sources(cpu_root):
    from ovlab_benchctl.policy_execution_identity import policy_execution_identity
    from ovlab_benchctl.policy_plugins import registry_scope
    from ovlab_benchctl.strict_yaml import load, dumps
    reference = 'examples/benchmark-plugin/configs/evaluate.yaml'
    with registry_scope(cpu_root, {}):
        expected = policy_execution_identity(cpu_root, reference, {})
        # A standalone deployment and evaluation must identify the same policy.
        assert expected == policy_execution_identity(cpu_root, 'examples/policy-plugin/configs/deployment.yaml', {})
        from ovlab_benchctl.config_bundle import ConfigBundleBuilder
        builder = ConfigBundleBuilder(cpu_root)
        bundle = builder.build(reference, None)
        with builder.materialize(bundle) as frozen:
            worker = cpu_root / 'worker'
            shutil.copytree(frozen, worker / 'configs')
            with registry_scope(worker, {}):
                assert expected == policy_execution_identity(worker, bundle.experiment, {})
        path = cpu_root / reference
        doc = load(path)
        doc['deployment']['execution'] = {'policy': binding()}
        path.write_text(dumps(doc))
        assert expected == policy_execution_identity(cpu_root, reference, {})
        changed = {'OVLAB_RESOLVED_CHECKPOINT_ID': 'example-constant', 'OVLAB_CHECKPOINT_SHA256': 'a' * 64}
        assert expected != policy_execution_identity(cpu_root, reference, changed)
        plugin = cpu_root / 'examples/policy-plugin/src/example_policy/plugin.py'
        plugin.write_text(plugin.read_text() + '\n# changed provider implementation\n')
        assert expected != policy_execution_identity(cpu_root, reference, {})


def test_managed_process_is_reaped_on_benchmark_failure(tmp_path, monkeypatch):
    """Exercise the real process context without requiring a container runtime."""
    import hashlib
    import socket
    import subprocess
    import sys
    import ovlab_benchctl.execution_backend as backend
    from ovlab_benchctl.execution_engines import EngineCommand
    from ovlab_execution_sdk import Artifact, LaunchRequest
    path = tmp_path / 'fixture.sif'
    path.write_bytes(b'qualification fixture')
    spec = {**binding('apptainer'), 'artifact': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        spec['endpoint']['port'] = probe.getsockname()[1]
    request = LaunchRequest('owned', Artifact('sif', str(path), spec['sha256']), ('fixture',), network='host')
    process = None
    class FixtureEngine:
        def __init__(self, *args): pass
        def compile(self, request):
            return EngineCommand((sys.executable, '-c', 'import time; time.sleep(120)'), {}, {})
        def verify_artifact(self, artifact): pass
    def start(*args, **kwargs):
        nonlocal process
        process = subprocess.Popen(*args, **kwargs)
        return process
    monkeypatch.setattr(backend, 'ApptainerEngine', FixtureEngine)
    monkeypatch.setattr(backend, 'preflight_policy', lambda *_: None)
    monkeypatch.setattr(backend, 'check_endpoint', lambda *_: None)
    # The fixture has no listener. The context owns and terminates only this child.
    with pytest.raises(RuntimeError, match='benchmark failure'):
        with policy_process(spec, request, popen=start):
            assert process.poll() is None
            raise RuntimeError('benchmark failure')
    assert process.poll() is not None


def test_neutral_benchmark_hook_does_not_require_legacy_container_declaration():
    from types import SimpleNamespace
    from ovlab_benchctl.execution_bindings import benchmark_requirements
    needs = RuntimeRequirements(gpu=False, transports=('tcp',))
    def forbidden(*args, **kwargs):
        pytest.fail('neutral plugin must not need a legacy container hook')
    def describe(document, **context):
        assert 'execution' not in context['deployment']
        return needs
    owner = SimpleNamespace(implementation=SimpleNamespace(
        execution_requirements=describe, resolve_deployment=forbidden),
        descriptor={'deployment': {'role': 'benchmark', 'image': 'fixture', 'image_env': 'FIXTURE_IMAGE'}})
    runtime, actual = benchmark_requirements(owner, {}, execution_profile={}, local_execution={},
        devices={}, environment={}, deployment={'execution': {'policy': binding()}})
    assert actual is needs and runtime.build_role == 'benchmark'


def test_sif_cannot_bypass_registered_plugin_build_identity(tmp_path, monkeypatch):
    import hashlib
    import ovlab_benchctl.execution_backend as backend
    path = tmp_path / 'fixture.sif'
    path.write_bytes(b'fixture')
    spec = {**binding('apptainer'), 'artifact': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setattr(backend.ApptainerEngine, 'available', lambda *_: True)
    monkeypatch.setattr(backend.ApptainerEngine, 'inspect_labels', lambda *_: {'plugin-build': 'different'})
    with pytest.raises(ExecutionCompatibilityError, match='metadata differs'):
        backend.preflight_policy(spec, expected_labels={'plugin-build': 'selected'})


def test_busy_external_endpoint_fails_readiness_and_closes_only_probe(monkeypatch):
    import ovlab_remote_policy
    from ovlab_benchctl.execution_backend import check_endpoint
    from ovlab_execution_sdk import Endpoint
    closed = []
    class BusyClient:
        def __init__(self, *args, **kwargs): pass
        def connect(self): pass
        def health(self): return {'state': 'episode_active'}
        def close_socket(self): closed.append(True)
    monkeypatch.setattr(ovlab_remote_policy, 'TcpPolicyClient', BusyClient)
    with pytest.raises(ExecutionCompatibilityError, match='not ready'):
        check_endpoint(Endpoint('tcp', host='127.0.0.1', port=8123))
    assert closed == [True]
