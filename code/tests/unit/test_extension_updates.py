"""Pin updates preserve prior registrations until candidate controls validate."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigSchemaError
from ovlab_benchctl.plugin_projects import register_extension_project, update_extension_project

ROOT = Path(__file__).resolve().parents[3]


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


@pytest.fixture
def pinned_module(tmp_path):
    project = tmp_path / 'project'
    shutil.copytree(ROOT / 'examples/module-extensions/metric-example', project)
    git(project, 'init', '-q')
    git(project, 'config', 'user.name', 'Fixture')
    git(project, 'config', 'user.email', 'fixture@example.invalid')
    git(project, 'add', '.')
    git(project, 'commit', '-qm', 'initial')
    initial = git(project, 'rev-parse', 'HEAD')
    manifest_path = project / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['version'] = '1.0.1'
    manifest_path.write_text(json.dumps(manifest))
    metadata = project / 'pyproject.toml'
    metadata.write_text(metadata.read_text().replace('version = "1.0.0"', 'version = "1.0.1"'))
    git(project, 'add', '.')
    git(project, 'commit', '-qm', 'candidate')
    candidate = git(project, 'rev-parse', 'HEAD')
    root = tmp_path / 'host'
    shutil.copytree(ROOT / 'config', root / 'config')
    (root / 'plugins').mkdir()
    (root / 'plugins/registry.json').write_text(json.dumps({'schema_version': 'ovlab.extensions/v1', 'projects': {}}))
    registry = root / 'configs/extensions/registry.json'
    registry.parent.mkdir(parents=True)
    registry.write_text((root / 'plugins/registry.json').read_text())
    register_extension_project(root, project.as_uri(), commit=initial, registry_path=registry, category='module')
    return root, registry, project, initial, candidate


def update(fixture, **kwargs):
    root, registry, project, initial, candidate = fixture
    return update_extension_project(root, 'example-metric', commit=candidate,
        expected_commit=initial, registry_path=registry, category='module', **kwargs)


def test_exact_pin_update_checks_candidate_and_preserves_old_cache(pinned_module):
    root, registry, project, initial, candidate = pinned_module
    result = update(pinned_module)
    assert result['candidate_checked'] and result['side_effects_performed']
    assert result['runtime_tested'] is False
    assert result['previous_source']['commit'] == initial
    assert json.loads(registry.read_text())['projects']['example-metric']['source']['commit'] == candidate
    assert len(list((root / 'plugins/.cache/extensions').glob('*/external/project'))) == 2
    before = registry.read_bytes()
    with pytest.raises(ConfigCompatibilityError, match='expected commit'):
        update(pinned_module)
    assert registry.read_bytes() == before
    rollback = update_extension_project(root, 'example-metric', commit=initial, expected_commit=candidate,
        registry_path=registry, category='module')
    assert rollback['candidate_checked']
    assert json.loads(registry.read_text())['projects']['example-metric']['source']['commit'] == initial


def test_pin_update_dry_run_fetches_nothing(pinned_module, monkeypatch):
    import ovlab_benchctl.extension_sources as sources
    def forbidden(*args, **kwargs):
        raise AssertionError('dry-run acquired a candidate')
    monkeypatch.setattr(sources, 'prepare_projects', forbidden)
    registry = pinned_module[1]
    before = registry.read_bytes()
    result = update(pinned_module, dry_run=True)
    assert not result['candidate_checked'] and not result['side_effects_performed']
    assert registry.read_bytes() == before


@pytest.mark.parametrize('bad_change', ['api', 'category', 'id', 'config'])
def test_invalid_candidate_leaves_registry_unchanged(pinned_module, bad_change):
    root, registry, project, initial, candidate = pinned_module
    manifest_path = project / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    if bad_change == 'api':
        manifest['providers']['trace-length']['api_version'] = '999'
    elif bad_change == 'category':
        manifest['category'] = 'plugin'
    elif bad_change == 'id':
        manifest['id'] = 'another-project'
    else:
        (project / 'configs/default.yaml').write_text('kind: metric\nsettings: {multiplier: -1}\n')
    manifest_path.write_text(json.dumps(manifest))
    git(project, 'add', '.')
    git(project, 'commit', '-qm', 'bad candidate')
    candidate = git(project, 'rev-parse', 'HEAD')
    before = registry.read_bytes()
    with pytest.raises((ConfigCompatibilityError, ConfigSchemaError, ValueError)):
        update((root, registry, project, initial, candidate))
    assert registry.read_bytes() == before


def test_competing_registry_edit_is_preserved(pinned_module, monkeypatch):
    from ovlab_benchctl import plugin_catalog
    registry = pinned_module[1]
    check = plugin_catalog.check_project
    changed = registry.read_text() + '\n'
    def competing_edit(*args, **kwargs):
        result = check(*args, **kwargs)
        registry.write_text(changed)
        return result
    monkeypatch.setattr(plugin_catalog, 'check_project', competing_edit)
    with pytest.raises(ConfigCompatibilityError, match='registry changed'):
        update(pinned_module)
    assert registry.read_text() == changed
    assert not list(registry.parent.glob('.extension-registry-*'))


def test_cli_update_requires_explicit_registry_and_expected_pin():
    from ovlab_benchctl.command_parser import build_parser
    parser = build_parser()
    for category in ('plugin', 'module'):
        with pytest.raises(SystemExit):
            parser.parse_args([category, 'update', 'sample', '--commit', 'a' * 40])
        args = parser.parse_args([category, 'update', 'sample', '--commit', 'a' * 40,
            '--expect-commit', 'b' * 40, '--registry', 'configs/extensions/candidate.json', '--dry-run'])
        assert args.expect_commit == 'b' * 40 and args.dry_run


def test_concurrent_registry_writers_cannot_publish_from_the_same_old_contents(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from ovlab_benchctl.plugin_projects import _write_extension_registry

    target = tmp_path / 'registry.json'
    target.write_text('{"initial":true}\n')
    before = target.read_bytes()
    barrier = Barrier(2)
    def publish(value):
        barrier.wait(timeout=10)
        try:
            _write_extension_registry(target, {'selected': value}, expected=before)
            return value
        except ConfigCompatibilityError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, ['one', 'two']))
    winners = [value for value in results if value]
    assert len(winners) == 1
    assert json.loads(target.read_text()) == {'selected': winners[0]}
    assert not list(tmp_path.glob('.extension-registry-*'))
