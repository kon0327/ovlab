"""Compact run summaries expose the same identifiers accepted by lookup."""
from ovlab_benchctl.cli import _compact
from ovlab_benchctl.experiment_references import find_experiment
from ovlab_benchctl.run_references import run_hash


def test_report_summary_shows_resolvable_run_id():
    run = 'plugin-pipeline-smoke-eval_2026-12-02_14-30-48_27165089'
    lines = _compact('report publish', {'status': 'completed', 'run_id': run}).splitlines()
    assert lines[1].split() == ['run', run]
    assert lines[2].split() == ['ID', run_hash(run)] == ['ID', '27165089']


def test_workflow_summary_shows_experiment_lookup_id(tmp_path):
    experiment = 'plugin-pipeline-smoke_2026-12-02_14-26-13_292fec2247'
    (tmp_path / experiment / '.experiment').mkdir(parents=True)
    lines = _compact('run', {'experiment_id': experiment, 'status': 'completed'}).splitlines()
    assert lines[1].split() == ['ID', '292fec2247']
    assert find_experiment(tmp_path, lines[1].split()[1]) == tmp_path / experiment


def test_plan_and_noncanonical_experiment_ids_do_not_invent_lookup_id():
    assert '\nID ' not in _compact('run', {'id': 'example', 'nodes': []})
    assert '\nID ' not in _compact('run', {'experiment_id': 'example_noncanonical', 'status': 'completed'})


def test_migrated_experiment_uses_its_eight_character_lookup_id(tmp_path):
    experiment = 'legacy_abcdef12'
    (tmp_path / experiment / '.experiment').mkdir(parents=True)
    lines = _compact('run', {'experiment_id': experiment}).splitlines()
    assert find_experiment(tmp_path, lines[1].split()[1]) == tmp_path / experiment


def test_single_run_verify_uses_run_identity_not_experiment_identity():
    run = 'plugin-pipeline-smoke-eval_2026-12-02_14-30-48_27165089'
    lines = _compact('run', {'source_type': 'run', 'id': run, 'status': 'verified',
                             'verified_runs': [{}]}).splitlines()
    assert lines[0].split() == ['run', run]
    assert lines[1].split() == ['ID', '27165089']


def test_all_run_status_summaries_expose_the_lookup_id():
    run = 'evaluation_2026-12-02_14-30-48_27165089'
    for command in ('eval run', 'eval inspect', 'eval verify', 'run inspect', 'run verify',
                    'report publish', 'report verify', 'train run', 'train status',
                    'train inspect', 'train verify'):
        result = {'run_path': '/runs/' + run} if command == 'eval run' else {'run_id': run}
        lines = _compact(command, result).splitlines()
        index = next(i for i, line in enumerate(lines) if line.split()[0] == 'run')
        assert lines[index + 1].split() == ['ID', '27165089'], command


def test_training_report_uses_actual_run_identity_not_report_name():
    lines = _compact('train report', {'name': 'report-name', 'training_run_id': 'train_abcdef12'}).splitlines()
    assert lines[1].split() == ['ID', 'abcdef12']
    assert '\nID ' not in _compact('train report', {'name': 'report-name'})


def test_legacy_run_uses_standard_stable_lookup_alias():
    run = 'legacy-run'
    lines = _compact('eval verify', {'run_id': run}).splitlines()
    assert lines[-1].split() == ['ID', run_hash(run)]



def test_report_verify_uses_verified_report_run_name():
    run = 'plugin-pipeline-smoke-eval_2026-12-02_14-30-48_27165089'
    lines = _compact('report verify', {'name': run, 'integrity': 'verified'}).splitlines()
    assert lines[0].split() == ['run', run]
    assert lines[1].split() == ['ID', '27165089']
