"""Verify benchmark placement without importing a simulator or allocating a GPU."""
from dataclasses import dataclass, replace
import os

import pytest

from helpers.benchmark_placement import AssignedBenchmark
from ovlab_benchmarks import BenchmarkPlugin
from ovlab_benchctl import benchmark_plugins as plugins
from ovlab_benchctl.errors import ConfigCompatibilityError
from ovlab_benchctl.extensions import ProviderRef


@dataclass(frozen=True)
class Resolved:
    scientific_config: dict
    scientific_config_hash: str
    benchmark_settings: dict
    execution_config: dict


@dataclass(frozen=True)
class Prepared:
    resolved: Resolved


@dataclass
class App:
    repository_root: object
    environment: dict

    def _local_profile(self, path):
        return path

    def _resolved_experiment(self, config, *, local_profile):
        lane = self.environment.get('SAMPLE_LANE', '0')
        metadata = {'lane': lane, 'renderer': {'device_id': 9, 'override_source': 'sample'}}
        return Resolved({'components': {'benchmark': {}}}, 'same', {'lane': lane},
                        {'benchmark': {'runtime': metadata}})


@pytest.fixture
def placement(tmp_path, monkeypatch):
    owner = plugins.LoadedBenchmark(ProviderRef('plugin', 'benchmark', 'sample', 'sample'),
                                    {'deployment': {'gpu': True}}, AssignedBenchmark())
    monkeypatch.setattr(plugins, 'benchmark_for_document', lambda *args: owner)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,5')
    monkeypatch.delenv('SAMPLE_LANE', raising=False)
    machine = tmp_path / 'machine.yaml'
    machine.write_text('devices:\n  primary_gpu: "cuda:0"\n')
    app = App(tmp_path, {'CUDA_VISIBLE_DEVICES': '2,5'})
    prepared = Prepared(app._resolved_experiment({}, local_profile=machine))
    return owner, (app, prepared, {}, machine)


def test_plugin_controls_only_its_own_placement(placement):
    owner, args = placement
    runtime = args[1].resolved.execution_config['benchmark']['runtime']
    assert plugins._runtime_identity(owner, runtime) == {'renderer': runtime['renderer']}
    owner.implementation.runtime_identity = BenchmarkPlugin.runtime_identity.__get__(owner.implementation)
    assert plugins._runtime_identity(owner, runtime) == runtime
    del owner.implementation.runtime_identity
    for device in ('2', '5'):
        with plugins.worker_runtime(*args, device, worker_count=2) as worker:
            assert worker.resolved.benchmark_settings == {'lane': device}
            assert os.environ['SAMPLE_LANE'] == os.environ['CUDA_VISIBLE_DEVICES'] == device
        assert 'SAMPLE_LANE' not in os.environ
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,5'
        assert runtime['lane'] == '0'


@pytest.mark.parametrize('change', ['device_id', 'override_source', 'science', 'ignored'])
def test_plugin_must_preserve_science_and_honor_assignment(placement, monkeypatch, change):
    _, args = placement
    resolve = App._resolved_experiment

    def changed(*args, **kwargs):
        selected = resolve(*args, **kwargs)
        if change == 'science':
            return replace(selected, scientific_config_hash='different')
        if change == 'ignored':
            return replace(selected, benchmark_settings={'lane': '0'})
        selected.execution_config['benchmark']['runtime']['renderer'][change] = 'different'
        return selected

    monkeypatch.setattr(App, '_resolved_experiment', changed)
    with pytest.raises(ConfigCompatibilityError, match='wrong lane' if change == 'ignored' else 'identity'):
        with plugins.worker_runtime(*args, '5', worker_count=2):
            pytest.fail('invalid worker accepted')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '2,5'
    assert 'SAMPLE_LANE' not in os.environ


@pytest.mark.parametrize('variable', ['CUDA_VISIBLE_DEVICES', 'OVLAB_ROOT', 'UNDECLARED'])
def test_worker_environment_is_limited_to_declared_variables(placement, variable):
    owner, args = placement
    owner.implementation.worker_environment = lambda settings, *, device: {variable: device}
    with pytest.raises(ConfigCompatibilityError, match='reserved|declared benchmark'):
        with plugins.worker_runtime(*args, '5'):
            pytest.fail('invalid override accepted')


@pytest.mark.parametrize('change', ['variable', 'image'])
def test_deployment_cannot_change_other_requirements(placement, change):
    owner, args = placement
    deploy = owner.implementation.resolve_deployment

    def changed(document, **kwargs):
        spec = deploy(document, **kwargs)
        if spec.environment['SAMPLE_LANE'] == '0':
            return spec
        if change == 'image':
            return replace(spec, image='sample:other')
        return replace(spec, environment={**spec.environment, 'SAMPLE_MODE': 'other'})

    owner.implementation.resolve_deployment = changed
    with pytest.raises(ConfigCompatibilityError, match='deployment requirements'):
        with plugins.worker_runtime(*args, '5'):
            pytest.fail('unrelated deployment change accepted')


def test_placement_needs_supported_api_and_both_hooks(placement, monkeypatch):
    owner, args = placement
    owner.implementation.worker_placement_api = '2'
    plugins.require_worker_placement(owner, worker_count=2, gpu=False)
    with plugins.worker_runtime(*args, None, worker_count=2) as worker:
        assert worker is args[1]
    with pytest.raises(ConfigCompatibilityError, match='unsupported worker placement API'):
        plugins.require_worker_placement(owner, worker_count=2, gpu=True)
    owner.implementation.worker_placement_api = '1'
    for name in ('worker_environment', 'validate_worker_placement'):
        with monkeypatch.context() as patch:
            patch.setattr(AssignedBenchmark, name, getattr(BenchmarkPlugin, name))
            with pytest.raises(ConfigCompatibilityError, match=name):
                plugins.require_worker_placement(owner, worker_count=2, gpu=True)


@pytest.mark.parametrize(('primary', 'device'), [
    ('cuda:2', '2'), ('2', '2'), ('GPU-abc', 'GPU-ABC'), ('cuda:GPU-abC', 'GPU-abc'),
])
def test_static_device_supports_an_unchanged_selector(primary, device):
    plugins._static_worker_device({'primary_gpu': primary}, device)


@pytest.mark.parametrize('primary', [None, 'cuda', 'cuda:0', '2,5', 'GPU-abc'])
def test_static_device_rejects_remapping_or_ambiguous_selector(primary):
    with pytest.raises(ConfigCompatibilityError):
        plugins._static_worker_device({'primary_gpu': primary}, '2')
