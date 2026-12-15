"""One experiment owner for source configurations and persisted run trees."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers.configuration_fixtures import training_config, training_document, evaluation_document
from helpers.metric_modules import standard_registry
from helpers.runner_fixtures import TrackingBenchmark, TrackingPolicy, runner_plan
from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.experiment_references import find_experiment
from ovlab_benchctl.experiment_workflow import (
    ExperimentIntegrityError, ExperimentSpecError, ExperimentWorkflow, _spec_hash,
)
from ovlab_benchctl.report_auto import generate_report
from ovlab_benchctl.run_references import RunReferenceAmbiguousError, RunReferenceError
from ovlab_benchctl.strict_yaml import dumps
from ovlab_benchctl.training_composition import load_training_profile
from ovlab_runner import (
    DeterministicClock, ExperimentRunner, FilesystemRunArtifactStore,
    RunConfigurationSnapshot, RunIntegrityError,
)

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def selected_overview_worker(monkeypatch):
    from ovlab_benchctl import report_workflow
    def invoke(root, environment, plan_path, result_path, output, config, *, runner=None):
        return report_workflow.render_workflow_overview(root, environment,
            json.loads(Path(plan_path).read_text()), json.loads(Path(result_path).read_text()),
            output, reporting={"config": config})
    monkeypatch.setattr(report_workflow, "_invoke_overview_worker", invoke)


def _hash_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('phase', ['train', 'evaluate'])
def test_standalone_sources_share_the_tree_plan_and_remain_unchanged(tmp_path, phase):
    workflow = ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(tmp_path / 'data'), 'OVLAB_REPORT_CONFIG': 'module://reports-standard/report/default.yaml'})
    source_path = tmp_path / (phase + '.yaml')
    source_path.write_text(dumps(training_document() if phase == 'train' else evaluation_document()))
    before = source_path.read_bytes()
    first = workflow.plan(source_path)
    assert first == workflow.plan(source_path)
    assert first['steps'] == [{'node': '', 'phase': phase}]
    assert first['nodes'][0]['execute'] == [phase]
    assert first['nodes'][0]['configuration'][phase]['document']['kind'] in {'training', 'experiment'}
    assert workflow.verify(source_path)['source_type'] == 'configuration'
    assert source_path.read_bytes() == before
    assert not (tmp_path / 'data').exists()


@pytest.mark.parametrize('phase', ['train', 'evaluate'])
def test_external_standalone_yaml_resolves_extends_before_normalizing(tmp_path, phase):
    if phase == 'train':
        document = training_document()
        child = {'kind': 'training', 'extends': 'base.yaml', 'training': {'max_steps': 2}}
    else:
        document = evaluation_document()
        child = {'kind': 'experiment', 'extends': 'base.yaml', 'experiment': {'name': 'Inherited external evaluation'}}
    (tmp_path / 'base.yaml').write_text(dumps(document))
    source = tmp_path / 'child.yaml'
    source.write_text(dumps(child))
    plan = ExperimentWorkflow(ROOT, environment={'OVLAB_REPORT_CONFIG': 'module://reports-standard/report/default.yaml'}).plan(source)
    resolved = plan['nodes'][0]['configuration'][phase]['document']
    assert 'extends' not in resolved
    if phase == 'train':
        assert resolved['training']['max_steps'] == 2
    else:
        assert resolved['experiment']['name'] == 'Inherited external evaluation'


def test_bare_experiment_names_are_unique_across_all_source_types(tmp_path):
    root = tmp_path / "ovlab"
    for folder in ("examples/experiments", "experiments/training"):
        target = root / folder / "duplicate.yaml"
        target.parent.mkdir(parents=True)
        target.write_text(dumps({'schema_version': 'ovlab.experiment/v1', 'kind': 'workflow',
            'reporting': {'config': 'module://reports-standard/report/workflow.yaml'},
                                 'id': 'empty', 'name': 'Empty', 'execute': []}))
    with pytest.raises(ExperimentSpecError, match='ambiguous'):
        ExperimentWorkflow(root).plan('duplicate')
    assert ExperimentWorkflow(ROOT).plan('mock-smoke')['steps'] == [{'node': '', 'phase': 'evaluate'}]
    with pytest.raises(ExperimentSpecError, match='kind'):
        ExperimentWorkflow(ROOT).plan('plugin://openvla/policy/default.yaml')


def _tree():
    train = training_config()
    train['patch']['training']['max_steps'] = 2
    return {'schema_version': 'ovlab.experiment/v1', 'kind': 'workflow',
            'reporting': {'config': 'module://reports-standard/report/workflow.yaml'}, 'id': 'study', 'name': 'Study',
            'execution': {'max_workers': 1}, 'config': {'train': train},
            'children': [{'id': 'a', 'execute': ['train']},
                         {'id': 'b', 'execute': ['train'], 'config': {'train': {'patch': {'training': {'seed': 99}}}}}]}


def test_execution_settings_and_configuration_inherit_from_yaml(tmp_path):
    source = tmp_path / 'tree.yaml'
    source.write_text(dumps(_tree()))
    plan = ExperimentWorkflow(ROOT, environment={'OVLAB_REPORT_CONFIG': 'module://reports-standard/report/default.yaml'}).plan(source)
    assert plan['execution'] == {'mode': 'sequential', 'max_workers': 1}
    for node in plan['nodes'][1:]:
        assert node['configuration']['train']['document']['training']['max_steps'] == 2
    assert plan['nodes'][2]['configuration']['train']['document']['training']['seed'] == 99
    assert plan['nodes'][1]['configuration']['train']['document']['training']['seed'] != 99


def test_plugin_smoke_binds_training_output_and_explicit_report_configuration():
    plan = ExperimentWorkflow(ROOT).plan('examples/experiments/plugin-pipeline-smoke.yaml')
    assert plan['execution']['max_workers'] == 1
    root, evaluation = plan['nodes']
    train = root['configuration']['train']['document']
    assert root['execute'] == ['train']
    assert train['training']['max_steps'] == 3
    assert len(train['dataset']['partition']['groups']) == 1
    config = evaluation['configuration']['evaluate']
    assert config['checkpoint_from'] == ''
    assert config['component_documents']['benchmark']['document']['settings']['task_indices'] == [0]
    assert config['document']['reporting']['enabled'] is True
    assert evaluation['execute'] == ['evaluate']


@pytest.mark.parametrize('workers', [0, 33, True, '2'])
def test_invalid_yaml_scheduling_is_rejected(tmp_path, workers):
    document = _tree()
    document['execution']['max_workers'] = workers
    source = tmp_path / 'tree.yaml'
    source.write_text(dumps(document))
    with pytest.raises(ExperimentSpecError, match='execution.max_workers'):
        ExperimentWorkflow(ROOT).plan(source)


def test_standalone_execution_has_experiment_metadata_and_scoped_worker(tmp_path):
    calls = []
    def worker(command, **kwargs):
        calls.append(command[1])
        instance = kwargs['env']['OVLAB_EXPERIMENT_ID']
        result = ({'run_path': str(tmp_path / 'runs' / instance / 'evaluate' / 'run-one')}
                  if command[1] == '_native-run' else {'status': 'completed'})
        return SimpleNamespace(returncode=0, stdout=json.dumps({'status': 'success', 'result': result}))
    result = ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(tmp_path)}, runner=worker).run('examples/experiments/mock-smoke.yaml')
    assert result['status'] == 'completed'
    assert calls == ['_native-run', 'report']
    metadata = tmp_path / 'runs' / result['experiment_id'] / '.experiment'
    assert {p.name for p in metadata.iterdir()} == {'spec.json', 'spec.yaml', 'plan.json', 'result.json', 'receipts'}
    receipt, = (metadata / 'receipts').glob('evaluate-*.json')
    assert json.loads(receipt.read_text()) == result['nodes']['']['evaluate']
    plan = json.loads((metadata / 'plan.json').read_text())
    assert plan['steps'] == [{'node': '', 'phase': 'evaluate'}]
    assert json.loads((metadata / 'spec.json').read_text())['kind'] == 'experiment'


@pytest.fixture
def stored_experiment(tmp_path):
    instance = 'study_2026-11-11_12-00-00_24265044c1'
    root = tmp_path / 'runs' / instance
    parent = root / 'evaluate' / 'model' / 'task'
    store = FilesystemRunArtifactStore(parent)
    runner = ExperimentRunner(
        runner_plan(), TrackingBenchmark(maximum_steps=3), TrackingPolicy(), store,
        clock=DeterministicClock(),
        metric_registry=standard_registry(),
        configuration_snapshot=RunConfigurationSnapshot(
            'schema_version: "0.1.0"\nkind: scientific_experiment\n',
            f'scientific_config_hash: {"a" * 64}\nexecution_config_hash: {"b" * 64}\n',
            'a' * 64, 'b' * 64),
    )
    runner.connect()
    runner.run()
    run = store._run_path(runner.plan.run_context.run_id)
    spec = {'schema_version': 'ovlab.experiment/v1', 'kind': 'workflow',
            'reporting': {'config': 'module://reports-standard/report/workflow.yaml'}, 'id': 'study', 'name': 'Study',
            'children': [{'id': 'model', 'children': [{'id': 'task', 'execute': ['evaluate'],
                         'config': {'evaluate': {'profile': 'examples/experiments/mock-smoke.yaml'}}}]}]}
    source = tmp_path / 'source.yaml'
    source.write_text(dumps(spec))
    plan = ExperimentWorkflow(ROOT, environment={'OVLAB_REPORT_CONFIG': 'module://reports-standard/report/default.yaml'}).plan(source)
    metadata = root / '.experiment'
    metadata.mkdir()
    documents = {'spec': spec, 'plan': {**plan, 'experiment_id': instance},
                 'result': {'schema_version': 'ovlab.experiment-result/v1', 'experiment_id': instance,
                            'spec_hash': _spec_hash(spec), 'status': 'completed',
                            'nodes': {'model/task': {'evaluate': {'run_id': run.name}}}}}
    for name, document in documents.items():
        (metadata / f'{name}.json').write_text(json.dumps(document))
    return tmp_path, root, run


def test_verify_instance_by_full_id_hash_or_path_is_read_only(stored_experiment):
    data, root, run = stored_experiment
    before = _hash_tree(data / 'runs')
    workflow = ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(data)})
    for reference in (root.name, '24265044c1', root):
        result = workflow.verify(reference)
        assert result['status'] == 'verified' and result['source_type'] == 'experiment'
        assert result['experiment_id'] == root.name
        assert len(result['verified_runs']) == 1
        assert result['verified_runs'][0]['integrity'] == 'verified'
    assert _hash_tree(data / 'runs') == before
    assert workflow.verify(str(run))['source_type'] == 'run'


def test_verify_instance_detects_tampered_canonical_evidence(stored_experiment):
    data, root, run = stored_experiment
    array = next(run.glob('tasks/*/episodes/*/arrays/*.npy'))
    array.write_bytes(array.read_bytes() + b'tampered')
    with pytest.raises(RunIntegrityError):
        ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(data)}).verify('24265044c1')


@pytest.mark.parametrize('damage', ['spec', 'missing-phase', 'extra-phase', 'symlink'])
def test_verify_rejects_inconsistent_experiment_metadata(stored_experiment, damage):
    data, root, run = stored_experiment
    metadata = root / '.experiment'
    if damage == 'spec':
        path = metadata / 'spec.json'
        document = json.loads(path.read_text()); document['name'] = 'changed'; path.write_text(json.dumps(document))
    elif damage == 'symlink':
        path = metadata / 'spec.json'
        real = metadata / 'other.json'; path.rename(real); path.symlink_to(real)
    else:
        path = metadata / 'result.json'
        document = json.loads(path.read_text())
        if damage == 'missing-phase':
            document['nodes'] = {}
        else:
            document['nodes']['extra'] = {'evaluate': {'run_id': 'extra'}}
        path.write_text(json.dumps(document))
    with pytest.raises(ExperimentIntegrityError):
        ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(data)}).verify('24265044c1')


def test_instance_hash_is_shared_with_automatic_reporting(stored_experiment):
    data, root, run = stored_experiment
    calls = []
    def worker(args, **kwargs):
        calls.append(kwargs['env']['OVLAB_EXPERIMENT_ID'])
        return SimpleNamespace(returncode=0, stdout=json.dumps({'status': 'success', 'result': {'output': '/exports/one'}}))
    result = generate_report('24265044c1', repository_root=ROOT, environment={'OVLAB_DATA_ROOT': str(data)}, runner=worker)
    assert result['source_type'] == 'experiment' and result['source'] == root.name
    assert calls == [root.name]


def test_instance_hash_rejects_collisions_and_symbolic_links(tmp_path):
    runs = tmp_path / 'runs'
    for name in ('a_24265044c1', 'b_24265044c1'):
        (runs / name / '.experiment').mkdir(parents=True)
    with pytest.raises(RunReferenceAmbiguousError):
        find_experiment(runs, '24265044c1')
    (runs / 'link').symlink_to(runs / 'a_24265044c1')
    with pytest.raises(RunReferenceError):
        find_experiment(runs, 'link')


def test_migrated_instances_verify_original_inventory_and_report_by_hash(stored_experiment):
    from ovlab_benchctl.experiment_migration import _inventory
    data, root, run = stored_experiment
    destination = root / 'evaluate' / run.name
    run.rename(destination)
    metadata = root / '.experiment'
    migration = {'schema_version': 'ovlab.experiment-migration/v1',
                 'source_inventory': _inventory(destination)}
    spec = {'schema_version': 'ovlab.experiment/v1', 'kind': 'workflow',
            'reporting': {'config': 'module://reports-standard/report/workflow.yaml'}, 'id': root.name,
            'name': 'Migrated evaluation', 'execute': []}
    plan = {'schema_version': 'ovlab.experiment-plan/v1', 'experiment_id': root.name,
            'nodes': [{'id': root.name, 'path': ''}], 'steps': [], 'migration_only': True}
    result = {'schema_version': 'ovlab.experiment-result/v1', 'experiment_id': root.name,
              'status': 'migrated', 'migration': migration,
              'nodes': {'': {'evaluate': {'run_id': run.name, 'status': 'completed'}}}}
    for name, document in {'spec': spec, 'plan': plan, 'result': result, 'migration': migration}.items():
        (metadata / f'{name}.json').write_text(json.dumps(document))
    workflow = ExperimentWorkflow(ROOT, environment={'OVLAB_DATA_ROOT': str(data)})
    assert workflow.verify('24265044c1')['status'] == 'verified'
    def worker(args, **kwargs):
        return SimpleNamespace(returncode=0, stdout=json.dumps({'status': 'success', 'result': {'output': '/exports/one'}}))
    reported = generate_report('24265044c1', repository_root=ROOT, environment=workflow.environment, runner=worker,
                               config='module://reports-standard/report/workflow.yaml')
    assert reported['source_type'] == 'experiment' and len(reported['exports']) == 1
    migration['source_inventory']['sha256'] = '0' * 64
    result['migration'] = migration
    (metadata / 'migration.json').write_text(json.dumps(migration))
    (metadata / 'result.json').write_text(json.dumps(result))
    with pytest.raises(ExperimentIntegrityError, match='original inventory'):
        workflow.verify('24265044c1')
