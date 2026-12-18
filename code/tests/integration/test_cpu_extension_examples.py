"""Independent example projects exercise SDKs, public planning and canonical output."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def example_root(tmp_path):
    root = tmp_path / 'checkout'
    for relative in ('config', 'examples/policy-plugin', 'examples/benchmark-plugin', 'modules/metrics-standard', 'modules/reports-standard'):
        shutil.copytree(ROOT / relative, root / relative, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for relative in ('deploy/compose/compose.yaml', 'deploy/docker/Dockerfile.reporting',
                     'deploy/docker/install-ovlab-packages.sh', 'deploy/locks/reporting.pylock.toml',
                     'deploy/locks/reporting.requirements.txt', 'VERSION'):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    configure = runpy.run_path(str(root / 'examples/benchmark-plugin/configure.py'))['configure']
    configure(root, data_root=tmp_path / 'data')
    from helpers.example_plugins import isolated_example_plugins
    with isolated_example_plugins():
        yield root


def environment(root):
    values = dict(os.environ)
    values.update(
        OVLAB_ROOT=str(root),
        OVLAB_PYTHON=sys.executable,
        OVLAB_EXTENSION_REGISTRY=str(root / 'configs/extensions/cpu-example.json'),
        OVLAB_LOCAL_PROFILE=str(root / 'configs/local/cpu-plugin-example.yaml'),
        OVLAB_COMPOSE_ENV_FILE=str(root / 'configs/local/cpu-plugin-example.env'),
        OVLAB_PROGRESS='off',
    )
    values.pop('OVLAB_PLUGIN_REGISTRY', None)
    return values


def test_configure_is_idempotent_and_preserves_registration_and_edits(example_root):
    root = example_root
    configure = runpy.run_path(str(root / 'examples/benchmark-plugin/configure.py'))['configure']
    data = root.parent / 'data'
    sentinel = root / 'plugins/registry.json'
    sentinel.parent.mkdir()
    sentinel.write_text('{"preserve": true}\n')
    before = sentinel.read_bytes()
    expected = configure(root, data_root=data, dry_run=True)
    assert len(expected) == 5 and configure(root, data_root=data) == expected
    assert sentinel.read_bytes() == before
    experiment = root / 'configs/evaluation/cpu-plugin-example.yaml'
    experiment.write_text(experiment.read_text() + '# user edit\n')
    with pytest.raises(ValueError, match='preserving modified'):
        configure(root, data_root=data)


def test_example_control_entrypoints_and_deployment_hook_are_stdlib_only():
    script = '''
import importlib.abc, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("policy-plugin", "benchmark-plugin"):
    sys.path.insert(0, str(root / "examples" / name / "src"))
blocked = {"numpy", "torch", "libero", "mujoco", "robosuite", "ovlab_core", "ovlab_runner", "ovlab_benchctl"}
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked or fullname.endswith(".runtime"):
            raise AssertionError("runtime import: " + fullname)
sys.meta_path.insert(0, Reject())
from example_policy.plugin import plugin as policy
from example_benchmark.plugin import plugin as benchmark
document = {"type": "example_planar", "settings": {"task_ids": "all", "action": {"interface_ref": "fixture"}}}
spec = benchmark.resolve_deployment(document, execution_profile={}, local_execution={}, devices={}, environment={}, deployment={})
assert not spec.requires_gpu and not spec.environment and not spec.mounts
assert policy.api_version == "2"
'''
    result = subprocess.run([sys.executable, '-c', script, str(ROOT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cpu_examples_resolve_freeze_run_metrics_and_current_report(example_root):
    script = '''
import os, sys
from dataclasses import replace
from pathlib import Path
from ovlab_benchctl import ConfigResolver
from ovlab_benchctl.benchmark_plugins import benchmark_for_document, create_adapter
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.metric_runtime import runtime_registry
from ovlab_benchctl.policy_plugins import registry_scope, plugin_for_type
from ovlab_core.contracts import RunContext, RunId
from ovlab_runner import ExperimentRunner, FilesystemRunArtifactStore, DeterministicClock, verify_run, recompute_run_metrics
from ovlab_runner.reporting import build_run_report
root = Path(sys.argv[1])
with registry_scope(root, dict(os.environ)):
    builder = ConfigBundleBuilder(root)
    document = builder.load_component("evaluation/cpu-plugin-example.yaml", "experiment")
    benchmark_doc = builder.load_component(document["components"]["benchmark"], "benchmark")
    policy_doc = builder.load_component(document["components"]["policy"], "policy")
    resolved = ConfigResolver(root / "configs", repository_root=root).resolve(
        root / "configs/evaluation/cpu-plugin-example.yaml", local_profile=os.environ["OVLAB_LOCAL_PROFILE"], environment=dict(os.environ))
    assert resolved.action_spec.dimension == 2
    ids = resolved.benchmark_context.task_set.task_ids
    assert tuple(map(str, ids)) == ("calibration:alpha", "reach:omega", "stability@hold")
    bundle = builder.build("evaluation/cpu-plugin-example.yaml", None)
    assert any(item["path"].endswith("task_catalog.json") for item in bundle.files)
    with builder.materialize(bundle) as frozen:
        assert (frozen / ".ovlab-bundle.json").is_file()
    owner = benchmark_for_document(benchmark_doc, root)
    benchmark = create_adapter(owner, resolved.benchmark_settings)
    policy_owner = plugin_for_type(policy_doc["type"], root, provider=policy_doc["provider"])
    policy = policy_owner.implementation.create_adapter(resolved.policy_settings)
    context = RunContext(RunId("cpu-example-integration"), 1, "CPU fixture", 7)
    plan = resolved.create_plan(context, ids)
    registry, configurations = runtime_registry(resolved.metric_settings, root, environment=dict(os.environ))
    plan = replace(plan, metric_configurations=configurations)
    store = FilesystemRunArtifactStore(root.parent / "canonical-runs")
    runner = ExperimentRunner(plan, benchmark, policy, store, clock=DeterministicClock(),
                              metric_registry=registry,
                              configuration_snapshot=resolved.configuration_snapshot())
    try:
        runner.connect()
        runner.run()
    finally:
        runner.close()
    path = store._run_path(context.run_id)
    assert verify_run(path)["verified_episode_count"] == 3
    replay = recompute_run_metrics(path, registry=registry, configurations=configurations)
    assert replay["all_results_agree"] and replay["checked_scopes"] == ["episode", "task"]
    from ovlab_reports_standard.derived import build_report_model
    derived = build_report_model(path)
    statistics = derived['tasks'][0]['episodes'][0]['trace_view']['action_component_statistics']
    assert set(statistics) == {'joint_0', 'joint_1'}
    report = build_run_report(path)
    assert report["status"] == "completed" and len(report["episodes"]) == 3
    assert {item["terminal_status"] for item in report["episodes"]} == {"success", "time_limit"}
'''
    result = subprocess.run([sys.executable, '-c', script, str(example_root)],
                            env=environment(example_root), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_public_cli_cpu_compose_plan_has_no_native_runtime_requirements(example_root):
    result = subprocess.run([str(ROOT / 'ovlab'), 'eval', 'run',
        'configs/evaluation/cpu-plugin-example.yaml', '--offline', '--dry-run', '--json'],
        env=environment(example_root), cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    document = json.loads(result.stdout)['result']
    assert document['side_effects_performed'] is False
    assert document['benchmark_provider'] == 'plugin:benchmark:example-benchmark/planar'
    assert document['renderer'] == ''


def test_frozen_benchmark_control_dependencies_and_selection_are_closed(example_root, tmp_path, monkeypatch):
    from ovlab_benchctl.config_bundle import ConfigBundleBuilder
    from ovlab_benchctl.policy_plugins import registry_scope
    root = example_root
    support = root / 'separate-control-project'
    support.mkdir()
    (support / 'fixture_support.py').write_text('VALUE = "only selected code"\n')
    project = root / 'examples/benchmark-plugin'
    manifest_path = project / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    provider = manifest['providers']['planar']
    manifest['sources']['control-support'] = {'kind':'local', 'path':str(support)}
    provider['sources'] = ['control-support']
    provider['control_sources'] = ['control-support']
    manifest['builds']['benchmark-example']['sources'] = ['control-support']
    manifest['providers']['unselected'] = {**provider, 'id':'unselected'}
    manifest_path.write_text(json.dumps(manifest))
    implementation = project / 'src/example_benchmark/plugin.py'
    implementation.write_text('from fixture_support import VALUE\n' + implementation.read_text())
    for name in list(sys.modules):
        if name == 'fixture_support' or name.startswith(('example_benchmark', 'example_policy')):
            monkeypatch.delitem(sys.modules, name)
    values = environment(root)
    with registry_scope(root, values):
        builder = ConfigBundleBuilder(root)
        bundle = builder.build('evaluation/cpu-plugin-example.yaml', None)
        with builder.materialize(bundle) as frozen:
            worker = tmp_path / 'worker'
            shutil.copytree(frozen, worker / 'configs')
    support.rename(root / 'unavailable-control-project')
    (root / 'examples').rename(root / 'unavailable-examples')
    values.update(OVLAB_ROOT=str(worker),
                  OVLAB_EXTENSION_REGISTRY=str(worker / 'configs/extensions/registry.json'),
                  OVLAB_PLUGIN_REGISTRY=str(worker / 'configs/plugins/registry.json'),
                  PYTHONPATH=os.pathsep.join(str(path) for path in ROOT.glob('code/**/src')))
    script = '''
from pathlib import Path
import sys
from ovlab_benchctl.benchmark_plugins import extension_catalog, benchmark_for_document
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.errors import ConfigReferenceError
root = Path(sys.argv[1])
builder = ConfigBundleBuilder(root)
document = builder.load_component('plugin://example-benchmark/benchmark.yaml', 'benchmark')
owner = benchmark_for_document(document, root)
assert owner.implementation.api_version == '1'
import fixture_support
assert Path(fixture_support.__file__).is_relative_to(root)
catalog = extension_catalog(root)
try: catalog.resolve_provider('plugin:benchmark:example-benchmark/unselected')
except ConfigReferenceError: pass
else: raise AssertionError('unselected provider escaped frozen selection')
'''
    completed = subprocess.run([sys.executable, '-c', script, str(worker)], env=values, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    missing = worker / 'configs/plugins/projects/example-benchmark/src/example_benchmark/plugin.py'
    missing.unlink()
    # Ambient host code must not rescue an incomplete frozen entrypoint.
    values['PYTHONPATH'] += os.pathsep + str(root / 'unavailable-examples/benchmark-plugin/src')
    completed = subprocess.run([sys.executable, '-c', script, str(worker)], env=values, text=True, capture_output=True)
    assert completed.returncode != 0 and 'entrypoint is missing' in completed.stderr


def test_independent_project_paths_and_shell_share_exact_data_roots(example_root, tmp_path):
    root = example_root
    # Remove generated files before choosing different inputs; modified outputs
    # are intentionally protected by the generator.
    for path in (root / 'configs').rglob('cpu-*'):
        if path.is_file():
            path.unlink()
    independent = tmp_path / "author's projects"
    policy, benchmark = independent / 'policy', independent / 'benchmark'
    shutil.move(root / 'examples/policy-plugin', policy)
    shutil.copytree(root / 'examples/benchmark-plugin', benchmark)
    configure = runpy.run_path(str(root / 'examples/benchmark-plugin/configure.py'))['configure']
    data = tmp_path / "data with $literal ' quote"
    configure(root, data_root=data, policy_project=policy, benchmark_project=benchmark)
    registry = json.loads((root / 'configs/extensions/cpu-example.json').read_text())
    assert registry['projects']['example-policy']['source']['path'] == str(policy)
    assert registry['projects']['example-benchmark']['source']['path'] == str(benchmark)
    script = root / 'configs/local/cpu-plugin-example.sh'
    result = subprocess.run(['bash', '-c', 'source "$1"; env -0', 'fixture', str(script)],
                            capture_output=True, check=True)
    values = dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item)
    assert values['OVLAB_MODEL_DATA_ROOT'] == str(data)
    assert values['OVLAB_RUNS_ROOT'] == str(data / 'runs')
    assert values['OVLAB_EXPORTS_ROOT'] == str(data / 'exports')
    assert values['OVLAB_LOCAL_PROFILE'] == str(root / 'configs/local/cpu-plugin-example.yaml')
    assert 'OVLAB_EXECUTION_PROFILE' not in values


def test_pytest_bootstrap_respects_explicit_cpu_registry(example_root):
    root = example_root
    result = subprocess.run([sys.executable, str(ROOT / 'deploy/scripts/test-extension-paths.py')],
                            env=environment(root), capture_output=True, text=True, check=True)
    paths = result.stdout.strip().split(os.pathsep)
    assert str(root / 'examples/policy-plugin/src') in paths
    assert str(root / 'examples/benchmark-plugin/src') in paths
    assert not any('/plugins/.cache/' in path for path in paths)


@contextmanager
def _cpu_peers(config, base):
    import socket
    import time
    from ovlab_benchctl.execution_backend import check_endpoint
    from ovlab_execution_sdk import Endpoint

    services, peers = [], []
    try:
        for index in range(2):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                endpoint = Endpoint('tcp', *sock.getsockname())
            backend = json.dumps({'engine': 'external', 'scheduler_gpu': {'selected': str(index)}})
            service = subprocess.Popen([sys.executable, '-c',
                'import sys; from ovlab_benchctl.application import OvlabApplication; '
                'OvlabApplication().serve(sys.argv[1], port=int(sys.argv[2]), persistent=True)',
                str(config), str(endpoint.port)], env={**base, 'OVLAB_EXECUTION_BACKEND': backend})
            services.append(service)
            for _ in range(150):
                assert service.poll() is None
                try:
                    check_endpoint(endpoint)
                    break
                except (ConnectionError, OSError, RuntimeError):
                    time.sleep(.1)
            else:
                pytest.fail('example service did not become ready')
            peers.append(endpoint.document())

        yield peers, backend
    finally:
        for service in services:
            service.terminate()
            service.wait(timeout=10)


def test_spawned_rollout_workers_resume_and_publish_once(example_root, tmp_path, monkeypatch):
    """Run real example peers and processes, then interrupt the final publication."""
    from ovlab_benchctl.application import OvlabApplication
    from ovlab_execution_sdk import ExecutionCompatibilityError
    from ovlab_runner import ExperimentRunner, verify_run

    base = environment(example_root)
    config = example_root / 'configs/evaluation/cpu-plugin-example.yaml'
    store, output = tmp_path / 'staging', tmp_path / 'evaluate'
    with _cpu_peers(config, base) as (peers, backend):
        serial = OvlabApplication(example_root, environment={
            **base, 'OVLAB_POLICY_ENDPOINT': json.dumps(peers[0])}).run(config, output_root=tmp_path / 'serial')
        env = dict(base, OVLAB_ROLLOUT_WORKERS='2', OVLAB_ROLLOUT_STORE=str(store),
                   OVLAB_ROLLOUT_ENDPOINTS=json.dumps(peers), OVLAB_EXECUTION_BACKEND=backend)
        app = OvlabApplication(example_root, environment=env)
        with monkeypatch.context() as patch:
            def interrupt(*args, **kwargs):
                raise InterruptedError('before assembly')
            patch.setattr(ExperimentRunner, 'run_from_units', interrupt)
            with pytest.raises(InterruptedError, match='before assembly'):
                app.run(config, output_root=output)
        assert not output.exists() or not list(output.iterdir())
        units = list((store / 'units').iterdir())
        assert len(units) == 3
        # Simulate one missing worker publication. The remaining two units are immutable.
        shutil.rmtree(units[0])
        before = {p: p.stat().st_mtime_ns for p in (store / 'units').rglob('*')}
        env.update(OVLAB_ROLLOUT_WORKERS='1', OVLAB_ROLLOUT_ENDPOINTS=json.dumps(peers[1:]),
                   OVLAB_EXECUTION_BACKEND=json.dumps({'engine': 'external', 'scheduler_gpu': {'selected': '7'}}))
        resumed = subprocess.run([str(ROOT / 'ovlab'), '_native-run', str(config), '--output-root',
                                  str(output), '--json'], env=env, capture_output=True, text=True, timeout=60)
        assert resumed.returncode == 0, (resumed.stderr, resumed.stdout)
        result = json.loads(resumed.stdout)['result']
        assert all(p.stat().st_mtime_ns == mtime for p, mtime in before.items())
        path = Path(result['run_path'])
        assert verify_run(path)['verified_episode_count'] == 3
        from ovlab_benchctl.rollout_coordinator import RolloutLaunch
        assert RolloutLaunch.parse(env).completed_run(output) == path
        assert result['scientific_config_hash'] == serial['scientific_config_hash']

        def outcomes(run):
            rows = {}
            for trace_path in run.glob('tasks/*/episodes/*/trace.json'):
                context = json.loads(trace_path.read_text())['episode_context']
                outcome = json.loads(trace_path.with_name('metadata.json').read_text())['result']
                outcome.pop('duration_ns')
                rows[context['task_id'], context['rollout_index'], context['seed']] = outcome
            return rows

        assert outcomes(path) == outcomes(Path(serial['run_path']))
        evidence = json.loads((path / 'manifest.started.json').read_text())['rollout_units']
        ports = {row['policy']['remote_policy']['transport']['port'] for row in evidence['runtimes'].values()}
        assert ports == {peer['port'] for peer in peers}
        (store / 'completed.json').unlink()  # publication succeeded, process died before its receipt
        assert app.run(config, output_root=output) == result
        assert list(output.iterdir()) == [path]
        env['OVLAB_CHECKPOINT_SHA256'] = 'f' * 64
        with pytest.raises(ExecutionCompatibilityError, match='identity differs'):
            app.run(config, output_root=output)
        del env['OVLAB_CHECKPOINT_SHA256']
        env['OVLAB_ROLLOUT_BLOCK_SIZE'] = '2'
        with pytest.raises(ExecutionCompatibilityError, match='identity differs'):
            app.run(config, output_root=output)


def test_engine_rollout_launch_binds_distinct_peers_and_devices(example_root, tmp_path, monkeypatch):
    """Compile both roles through real Docker launch contracts, stopping before launch."""
    from collections import defaultdict
    from types import SimpleNamespace
    from ovlab_benchctl import evaluation_execution as engines
    from ovlab_benchctl.strict_yaml import load, dumps
    from ovlab_execution_sdk import RuntimeRequirements

    config = example_root / 'configs/evaluation/cpu-plugin-example.yaml'
    doc = load(example_root / 'examples/benchmark-plugin/configs/evaluate.yaml')
    doc['deployment'].update(backend='engines', execution={
        'policy': {'engine': 'docker', 'endpoint': {'transport': 'tcp', 'host': '127.0.0.1', 'port': 8040}},
        'benchmark': {'engine': 'docker'}})
    config.write_text(dumps(doc))
    runs = tmp_path / 'runs'
    env = dict(environment(example_root), OVLAB_ROLLOUT_WORKERS='2', OVLAB_RUNS_ROOT=str(runs),
               OVLAB_ROLLOUT_STORE=str(runs / 'test' / '.experiment' / 'rollouts' / 'node'),
               OVLAB_GPU_POOL='2,4')
    engine = engines.EngineEvaluation(example_root, environment=env)
    plan = engine.plan(config)
    dry = engine.run(plan, dry_run=True)
    assert [ep['port'] for ep in dry['rollouts']['endpoints']] == [8040, 8041]
    assert not runs.exists()
    needs = RuntimeRequirements(gpu=True)
    monkeypatch.setattr(engines, 'policy_requirements', lambda *args: needs)
    monkeypatch.setattr(engine, '_benchmark_runtime', lambda *args: (None, needs))
    from dataclasses import replace
    from helpers.benchmark_placement import AssignedBenchmark
    from ovlab_benchctl.errors import ConfigCompatibilityError
    with pytest.raises(ConfigCompatibilityError, match="multi-worker GPU placement"):
        engine.run(plan, dry_run=True)
    original = engine._benchmark
    monkeypatch.setattr(engine, '_benchmark', lambda plan: replace(original(plan), implementation=AssignedBenchmark()))
    assert engine.run(plan, dry_run=True)["rollouts"]["workers"] == 2
    monkeypatch.setattr(engine, '_preflight_images', lambda plan: defaultdict(lambda: 'sha256:' + 'a' * 64))
    monkeypatch.setattr(engine, '_prepare_metric_execution', lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, '_prepare_report_execution', lambda *args, **kwargs: None)
    requests = []
    bind = engines.bind_job

    def capture(request, **kwargs):
        requests.append(request)
        return bind(request, **kwargs)

    monkeypatch.setattr(engines, 'bind_job', capture)
    monkeypatch.setattr(engines, 'run_job', lambda *args, **kwargs: SimpleNamespace(receipt={}, returncode=1))
    with pytest.raises(engines.EvaluationDeploymentError, match='compatibility validation failed'):
        engine.run(plan)
    benchmark, first, second = requests
    assert benchmark.gpu_device == '2,4'
    assert benchmark.environment['OVLAB_ROLLOUT_STORE'] == '/var/lib/ovlab/runs/test/.experiment/rollouts/node'
    assert benchmark.environment['OVLAB_ROLLOUT_DEVICES'] == '0,1'
    assert [(req.gpu_device, req.endpoint.port) for req in (first, second)] == [('2', 8040), ('4', 8041)]
    assert all('--persistent' in req.command for req in (first, second))

    # A previous allocation left a store. Only the benchmark checks its
    # contents. Exercise the managed path up to publication without services.
    store = Path(env['OVLAB_ROLLOUT_STORE'])
    (store / 'state.json').write_text('{}')
    invocations = []

    def offline_job(request, **kwargs):
        invocations.append(request)
        return SimpleNamespace(receipt={}, returncode=0)

    class PublicationReached(Exception):
        pass

    def completed_run(self, root):
        raise PublicationReached

    from ovlab_benchctl.managed_jobs import ManagedJobs
    monkeypatch.setattr(ManagedJobs, 'start', lambda *a, **k: pytest.fail('unexpected live policy'))
    monkeypatch.setattr(engines, 'run_job', offline_job)
    monkeypatch.setattr(engines.RolloutLaunch, 'completed_run', completed_run)
    with pytest.raises(PublicationReached):
        engine.run(plan)
    validation, assembly = invocations
    assert validation.name == 'ovlab-compatibility'
    assert assembly.environment['OVLAB_ROLLOUT_ASSEMBLY_ONLY'] == '1'
    assert json.loads(assembly.environment['OVLAB_ROLLOUT_POLICY_BACKEND'])['engine'] == 'docker'


def test_slurm_cli_recovers_native_tcp_graph_after_warning(example_root, tmp_path):
    """Local scheduler, real CLI sessions, real policy peers and an interrupted graph."""
    import signal
    import time
    from helpers.slurm import scheduler_commands
    from ovlab_benchctl.strict_yaml import load, dumps

    commands = scheduler_commands(tmp_path)
    root = example_root
    (root / 'ovlab').symlink_to(ROOT / 'ovlab')
    (root / 'code').symlink_to(ROOT / 'code')
    config = root / 'configs/evaluation/cpu-plugin-example.yaml'
    document = load(next((root / 'examples/benchmark-plugin').rglob('evaluate.yaml')))
    del document['deployment']
    document['reporting']['enabled'] = False
    config.write_text(dumps(document))
    data = tmp_path / 'data'
    env = dict(environment(root), PATH=str(commands) + os.pathsep + os.environ['PATH'],
               OVLAB_DATA_ROOT=str(data), OVLAB_RUNS_ROOT=str(data / 'runs'), OVLAB_EXPORTS_ROOT=str(data / 'exports'),
               OVLAB_REPORTING_RUNTIME='host', FAKE_DIR=str(commands))
    env.pop('SLURM_JOB_ID', None)
    with _cpu_peers(config, env) as (peers, _):
        env['OVLAB_ROLLOUT_ENDPOINTS'] = json.dumps(peers)
        submitted = subprocess.run([str(root / 'ovlab'), 'slurm', 'submit', str(config), '--max-segments', '3',
            '--time', '01:00:00', '--gpus', '0', '--rollout-workers', '2', '--json'],
            cwd=root, env=env, text=True, capture_output=True, check=True, timeout=60)
        chain = Path(json.loads(submitted.stdout)['result']['directory'])
        with subprocess.Popen(['bash', str(commands / '401')], cwd=root, env=dict(env, SLURM_JOB_ID='401'),
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as first:
            for _ in range(1200):
                stores = list((data / 'runs').glob('*/.experiment/rollouts/*/state.json'))
                if stores or first.poll() is not None:
                    break
                time.sleep(.025)
            first.send_signal(signal.SIGUSR1)
            out, err = first.communicate(timeout=90)
            assert first.returncode == 75 and len(stores) == 1, (out, err)
            assert json.loads(out)['errors'][0]['code'] == 'workflow_paused'
        state = json.loads((chain / 'state.json').read_text())
        assert state['expected']['job_id'] == '402'
        original = stores[0].read_bytes()
        config.unlink()
        resumed = subprocess.run(['bash', str(commands / '402')], cwd=root, env=dict(env, SLURM_JOB_ID='402'),
                                 capture_output=True, text=True, timeout=90)
        assert resumed.returncode == 0, (resumed.stdout, resumed.stderr)
        assert stores[0].read_bytes() == original
        assert (commands / 'log').read_text().endswith('scancel 403\n')
        verified = subprocess.run([str(root / 'ovlab'), 'run', '--verify', state['experiment_id'], '--json'],
                                  cwd=root, env=env, text=True, capture_output=True, check=True, timeout=60)
        assert json.loads(verified.stdout)['result']['status'] == 'verified'
