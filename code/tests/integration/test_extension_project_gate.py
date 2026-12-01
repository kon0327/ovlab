"""The independent-project gate checks installed wheels and their resource closure."""
from pathlib import Path
import runpy
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[3]
check = runpy.run_path(str(ROOT / 'deploy/scripts/check-extension-project.py'))['check']


def test_gate_checks_wheel_after_private_build_source_is_removed():
    result = check(ROOT / 'examples/module-extensions/metric-example')
    assert result['valid'] is True
    assert result['version'] == '1.0.0'
    assert result['variants'][0]['kind'] == 'metric'
    assert result['runtime_tested'] is False


def test_gate_rejects_wheel_that_omits_project_assets(tmp_path):
    source = tmp_path / 'project'
    shutil.copytree(ROOT / 'examples/module-extensions/metric-example', source)
    (source / 'setup.py').unlink()
    with pytest.raises(ValueError, match='complete extension project'):
        check(source)


def test_paired_benchmark_example_declares_companion_explicitly():
    result = check(ROOT / 'examples/benchmark-plugin',
                   companion_projects=[ROOT / 'examples/policy-plugin'])
    assert result['valid'] is True
    assert {item['kind'] for item in result['template_checks']} == {'benchmark', 'experiment'}
    assert all(item['complete'] for item in result['template_checks'])
