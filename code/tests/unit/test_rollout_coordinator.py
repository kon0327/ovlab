"""Placement controls must fail closed before starting policy or benchmark work."""
import json
import socket

import pytest

from ovlab_benchctl.rollout_coordinator import RolloutLaunch, _worker_device
from ovlab_benchctl.rollout_protocol import stable_backend
from ovlab_execution_sdk import Endpoint, ExecutionCompatibilityError


FIRST = Endpoint('tcp', '127.0.0.1', 8130)
SECOND = Endpoint('tcp', '127.0.0.1', 8131)


@pytest.fixture
def env(tmp_path):
    return {'OVLAB_ROLLOUT_WORKERS': '2', 'OVLAB_ROLLOUT_STORE': str(tmp_path / 'stage'),
            'OVLAB_ROLLOUT_ENDPOINTS': json.dumps([FIRST.document(), SECOND.document()])}


@pytest.mark.parametrize('name,value', [
    ('WORKERS', '0'), ('WORKERS', '65'), ('BLOCK_SIZE', '0'), ('BLOCK_SIZE', '-1'),
    ('DEVICES', '2,2'), ('DEVICES', '0'), ('STORE', '../store'), ('STORE', '/tmp/../other'),
    ('ENDPOINTS', '{}'), ('ENDPOINTS', 'null'), ('ENDPOINTS', '[false]'),
    ('ENDPOINTS', json.dumps([FIRST.document(), {**FIRST.document(), 'host': 'localhost'}])),
    ('ENDPOINTS', json.dumps([FIRST.document(), Endpoint('unix', path='/tmp/p.sock').document()])),
    ('ENDPOINTS', json.dumps([FIRST.document(), {**FIRST.document(), 'host': '0.0.0.0'}])),
])
def test_bad_launch(env, name, value):
    with pytest.raises(ExecutionCompatibilityError):
        RolloutLaunch.parse({**env, 'OVLAB_ROLLOUT_' + name: value})


def test_launch_requires_one_peer_per_worker_and_respects_binding(env, tmp_path):
    assert RolloutLaunch.parse({}) is None
    with pytest.raises(ExecutionCompatibilityError, match='external policy binding'):
        RolloutLaunch.parse(env, external=SECOND)
    with pytest.raises(ExecutionCompatibilityError, match='managed services'):
        RolloutLaunch.parse(env, managed=FIRST)
    launch = RolloutLaunch.parse(env, external=FIRST)
    with pytest.raises(ExecutionCompatibilityError, match='OVLAB_RUNS_ROOT'):
        launch.container_environment(tmp_path / 'other', gpu=False)
    assert launch.container_environment(tmp_path, gpu=False)['OVLAB_ROLLOUT_DEVICES'] == ''
    del env['OVLAB_ROLLOUT_ENDPOINTS']
    with pytest.raises(ExecutionCompatibilityError, match='per worker'):
        RolloutLaunch.parse(env, external=FIRST)
    assert RolloutLaunch.parse(env, managed=FIRST) == launch
    with pytest.raises(ExecutionCompatibilityError, match='port'):
        RolloutLaunch.parse(env, managed=Endpoint('tcp', '127.0.0.1', 65535))
    env.update(OVLAB_ROLLOUT_WORKERS='1', OVLAB_POLICY_ENDPOINT=json.dumps(FIRST.document()))
    assert RolloutLaunch.parse(env).endpoints == (FIRST,)
    assert not launch.store.exists()


def test_aliases_must_not_share_policy(env, monkeypatch):
    peers = [FIRST.document(), {**FIRST.document(), 'host': 'my-service'}]
    env['OVLAB_ROLLOUT_ENDPOINTS'] = json.dumps(peers)
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *args, **kwargs: [(0, 0, 0, '', ('127.0.0.1', 8130))])
    with pytest.raises(ExecutionCompatibilityError, match='distinct'):
        RolloutLaunch.parse(env).check_peer_aliases()


def test_device_remap_preserves_immutable_provenance():
    assert _worker_device(1, {}) == '1'
    assert _worker_device(1, {'CUDA_VISIBLE_DEVICES': '3,5'}) == '5'
    with pytest.raises(ExecutionCompatibilityError):
        _worker_device(1, {'CUDA_VISIBLE_DEVICES': '3'})
    backend = {'engine': 'apptainer', 'artifact': {'sha256': 'c' * 64}, 'site': {'mounts': []}}
    assert json.loads(stable_backend(json.dumps({**backend, 'scheduler_gpu': {'selected': '7'}}))) == backend


def test_plugin_environment_cannot_redirect_ownership():
    from ovlab_benchctl.errors import ConfigCompatibilityError
    from ovlab_benchctl.plugin_mounts import validate_runtime_environment
    with pytest.raises(ConfigCompatibilityError, match='reserved'):
        validate_runtime_environment({'OVLAB_ROLLOUT_STORE': '/tmp/other'})


def test_disabled_and_ambiguous_gpus_are_rejected():
    for value in ('', '-1', '0,00', '2,2'):
        with pytest.raises(ExecutionCompatibilityError, match='CUDA devices'):
            _worker_device(0, {'CUDA_VISIBLE_DEVICES': value})
    with pytest.raises(ExecutionCompatibilityError, match='backend identity'):
        stable_backend('[]')


def test_conflicting_coordinator_and_error_policy_cannot_start(env):
    import fcntl
    from types import SimpleNamespace
    from ovlab_benchctl.rollout_coordinator import coordinate
    from ovlab_runner.plan import EpisodeErrorPolicy

    launch = RolloutLaunch.parse(env)
    plan = SimpleNamespace(episode_error_policy=EpisodeErrorPolicy.CONTINUE_RUN)
    app = SimpleNamespace(environment=env, _config_path=lambda path: path,
                          _prepare_evaluation=lambda *args, **kwargs: SimpleNamespace(plan=plan))
    with pytest.raises(ExecutionCompatibilityError, match='stop_run'):
        coordinate(app, launch, 'experiment.yaml', None, None)
    assert not launch.store.exists()
    launch.store.mkdir()
    plan.episode_error_policy = EpisodeErrorPolicy.STOP_RUN
    with (launch.store / '.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        with pytest.raises(ExecutionCompatibilityError, match='another rollout coordinator'):
            coordinate(app, launch, 'experiment.yaml', None, None)
    assert not (launch.store / 'state.json').exists()


def _lost_process(factory, root, environment, launch, config, output_root, local_profile, rank, indices):
    import os
    import time
    (root / f'worker-{rank}').write_text(json.dumps(indices))
    if rank == 0:
        time.sleep(20)
    else:
        for _ in range(100):
            if (root / 'worker-0').exists():
                break
            time.sleep(.05)
        os._exit(73)


def test_lost_process_cancels_the_other_worker_and_retains_assignments(env, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import multiprocessing
    from ovlab_benchctl import rollout_coordinator as coordinator

    monkeypatch.setattr(coordinator, '_spawn_worker', _lost_process)
    app = SimpleNamespace(repository_root=tmp_path, environment=env)
    with pytest.raises(ExecutionCompatibilityError, match='ovlab-rollout-1 failed with exit code 73'):
        coordinator._dispatch(app, RolloutLaunch.parse(env), 'config.yaml', tmp_path, None, [2, 4, 5])
    assert not [p for p in multiprocessing.active_children() if p.name.startswith('ovlab-rollout-')]
    assert json.loads((tmp_path / 'worker-0').read_text()) == [2, 5]
    assert json.loads((tmp_path / 'worker-1').read_text()) == [4]


def test_gpu_placement_is_required_before_dispatch(env, monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from helpers.benchmark_placement import AssignedBenchmark
    from ovlab_benchctl import benchmark_plugins
    from ovlab_benchctl.errors import ConfigCompatibilityError
    from ovlab_benchctl.rollout_coordinator import _check_worker_placement

    owner = SimpleNamespace(implementation=AssignedBenchmark(), ref='sample',
                            descriptor={'deployment': {'gpu': False}})
    monkeypatch.setattr(benchmark_plugins, 'benchmark_for_document', lambda *args: owner)
    machine = tmp_path / 'machine.yaml'
    machine.write_text('devices:\n  primary_gpu: "cuda:0"\n')
    app = SimpleNamespace(repository_root='.', environment={'CUDA_VISIBLE_DEVICES': '2,5'},
                          _local_profile=lambda path: path)
    prepared = SimpleNamespace(resolved=SimpleNamespace(scientific_config={'components': {'benchmark': {}}},
                               execution_config={}, benchmark_context=object()))
    launch = RolloutLaunch.parse(env)
    # Actual requirements can differ from static deployment defaults.
    with pytest.raises(ExecutionCompatibilityError, match='device assignment'):
        _check_worker_placement(app, prepared, launch, machine)
    original = owner.implementation.resolve_deployment
    with monkeypatch.context() as patch:
        patch.setattr(owner.implementation, 'resolve_deployment',
                      lambda *args, **kw: replace(original(*args, **kw), requires_gpu=False))
        patch.setattr(owner.implementation, 'worker_placement_api', None)
        _check_worker_placement(app, prepared, launch, machine)
    launch = RolloutLaunch.parse({**env, 'OVLAB_ROLLOUT_DEVICES': '0,1'})
    _check_worker_placement(app, prepared, launch, machine)
    owner.implementation.worker_placement_api = None
    with pytest.raises(ConfigCompatibilityError, match='multi-worker GPU placement'):
        _check_worker_placement(app, prepared, launch, machine)
