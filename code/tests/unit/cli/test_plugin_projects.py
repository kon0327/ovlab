"""Standalone project acquisition, explicit configuration and frozen builds."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from ovlab_benchctl.config_bundle import ConfigBundleBuilder
from ovlab_benchctl.errors import ConfigCompatibilityError, ConfigSchemaError
from ovlab_benchctl.errors import ConfigReferenceError
from ovlab_benchctl.plugin_build import build_images
from ovlab_benchctl.plugin_projects import register_extension_project as register_project
from ovlab_benchctl.registry import registry_scope
from ovlab_benchctl.policy_plugins import plugin_for_type, registry_document
from ovlab_benchctl.strict_yaml import dumps, load

ROOT = Path(__file__).resolve().parents[4]


def git(root, *arguments):
    return subprocess.check_output(['git', '-C', str(root), *arguments], text=True).strip()


def initialize(root):
    git(root, 'init', '-q')
    git(root, 'config', 'user.name', 'Fixture')
    git(root, 'config', 'user.email', 'fixture@example.invalid')
    git(root, 'add', '.')
    git(root, 'commit', '-qm', 'fixture')


@pytest.fixture
def project(tmp_path, monkeypatch):
    root, plugin = tmp_path / 'ovlab', tmp_path / 'independent-plugin'
    shutil.copytree(ROOT / 'config', root / 'config')
    shutil.copytree(ROOT / 'examples/experiments', root / 'examples/experiments')
    (root / 'experiments/evaluation').mkdir(parents=True)
    for category in ('plugins', 'policies'):
        (root / 'configs' / category).mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / 'deploy/scripts', root / 'deploy/scripts')
    shutil.copytree(ROOT / 'examples/policy-plugin', plugin)
    (plugin / 'src/example_policy').rename(plugin / 'src/registered_policy')
    manifest = json.loads((plugin / 'extension.json').read_text())
    manifest['providers']['constant']['entrypoint'] = 'registered_policy.plugin:plugin'
    (plugin / 'extension.json').write_text(json.dumps(manifest))
    (root / 'configs/plugins').mkdir(exist_ok=True)
    (root / 'configs/extensions').mkdir()
    shutil.copytree(ROOT / 'examples/benchmark-plugin', root / 'examples/benchmark-plugin')
    (root / 'configs/extensions/registry.json').write_text(json.dumps({'schema_version': 'ovlab.extensions/v1',
        'projects': {'example-benchmark': {'source': {'kind':'local','path':'examples/benchmark-plugin'}},
                     'metrics-standard': {'source': {'kind':'local','path':str(ROOT / 'modules/metrics-standard')}}}}))
    (root / 'deploy/docker').mkdir()
    (root / 'deploy/docker/base-images.lock').write_text('fixture')
    (root / 'VERSION').write_text('0.2.0')
    shutil.copyfile(ROOT / '.gitignore', root / '.gitignore')
    monkeypatch.delenv('OVLAB_EXTENSION_REGISTRY', raising=False)
    import sys
    for name in list(sys.modules):
        if name == 'registered_policy' or name.startswith('registered_policy.'):
            monkeypatch.delitem(sys.modules, name)
    return root, plugin


def configure_experiment(root):
    override = {'schema_version': '0.1.0', 'kind': 'policy', 'type': 'example_policy',
                'extends': 'plugin://example-policy/policy.yaml',
                'settings': {'action': {'action_interface': 'plugin://example-policy/interfaces/planar-v1.yaml'}}}
    (root / 'configs/policies/custom.yaml').write_text(dumps(override))
    experiment = load(root / 'examples/benchmark-plugin/configs/evaluate.yaml')
    experiment['components']['policy'] = 'policies/custom.yaml'
    experiment['resources']['registry'] = 'plugin://example-policy/resources.yaml'
    (root / 'experiments/evaluation/custom.yaml').write_text(dumps(experiment))
    return 'experiments/evaluation/custom.yaml'


def test_local_registration_discovers_capabilities_and_configurations(project):
    root, source = project
    result = register_project(root, str(source))
    assert result['project'] == 'example-policy'
    registry = registry_document(root)
    assert registry['projects']['example-policy']['checkpoint_catalogs'] == ['resources.yaml']
    assert registry['plugins']['plugin:policy:example-policy/constant']['capabilities']['quantization'] == ['none']
    plugin = plugin_for_type('example_policy', root)
    assert plugin.implementation.api_version == '2'
    assert not (root / 'external').exists()
    assert register_project(root, str(source))['providers'] == ['constant']
    registration = json.loads((root / 'configs/extensions/registry.json').read_text())
    registration['projects']['example-policy']['source']['path'] = '../independent-plugin'
    (root / 'configs/extensions/registry.json').write_text(json.dumps(registration))
    assert register_project(root, str(source))['providers'] == ['constant']


def test_remote_registration_pins_manifest_and_adapter_without_manual_checkout(project):
    root, source = project
    initialize(source)
    pinned = git(source, 'rev-parse', 'HEAD')
    (source / 'README.md').write_text('later upstream change')
    git(source, 'commit', '-qam', 'later upstream')
    register_project(root, source.as_uri(), commit=pinned)
    registry = registry_document(root)
    assert registry['sources']['example-policy/self']['commit'] == pinned
    assert plugin_for_type('example_policy', root).implementation.api_version == '2'
    assert not (root / 'external').exists()
    assert (root / 'plugins/.cache').is_dir()
    from ovlab_benchctl.extensions import ExtensionCatalog
    cached = ExtensionCatalog(root).project_root('example-policy')
    (cached / 'README.md').write_text('unregistered cached edits')
    assert 'example-policy' not in registry_document(root)['projects']
    with pytest.raises(ConfigCompatibilityError, match='differs from its pinned commit'):
        plugin_for_type('example_policy', root, provider='plugin:policy:example-policy/constant')


def test_remote_dry_run_does_not_acquire_or_write_project(project):
    root, source = project
    before = (root / 'configs/extensions/registry.json').read_bytes()
    result = register_project(root, 'https://example.invalid/plugin.git', commit='a' * 40, dry_run=True)
    assert result['side_effects_performed'] is False
    assert (root / 'configs/extensions/registry.json').read_bytes() == before
    assert not (root / 'plugins').exists()
    with pytest.raises(ConfigSchemaError, match='Git commit'):
        register_project(root, 'https://example.invalid/plugin.git', commit='main')


def test_remote_plugin_cannot_acquire_undeclared_host_filesystem_dependencies(project):
    root, source = project
    manifest = json.loads((source / 'extension.json').read_text())
    manifest['sources']['host-files'] = {'kind': 'local', 'path': str(root / 'configs')}
    (source / 'extension.json').write_text(json.dumps(manifest))
    initialize(source)
    before = (root / 'configs/extensions/registry.json').read_bytes()
    with pytest.raises(ConfigCompatibilityError, match='local dependencies must stay inside'):
        register_project(root, source.as_uri(), commit=git(source, 'rev-parse', 'HEAD'))
    assert (root / 'configs/extensions/registry.json').read_bytes() == before


@pytest.mark.parametrize('options', [{'offline': True}, {'dry_run': True}])
def test_uncached_remote_manifest_is_not_fetched_for_offline_or_dry_run(project, options):
    root, source = project
    registration = {'schema_version': 'ovlab.extensions/v1', 'projects': {'unknown': {'source': {
        'kind': 'git', 'url': 'https://example.invalid/plugin.git', 'commit': 'a' * 40}}}}
    (root / 'configs/extensions/registry.json').write_text(json.dumps(registration))
    with pytest.raises(ConfigReferenceError, match='unavailable offline|no cached manifest'):
        build_images(root, ['unknown/policy'], **options)
    if options.get('dry_run'):
        assert not (root / 'plugins').exists()


def test_invalid_manifest_does_not_change_registry(project):
    root, source = project
    before = (root / 'configs/extensions/registry.json').read_bytes()
    manifest = json.loads((source / 'extension.json').read_text())
    manifest['providers']['constant']['deployment']['image'] = 'unrelated:image'
    (source / 'extension.json').write_text(json.dumps(manifest))
    with pytest.raises(ConfigSchemaError, match='image differs'):
        register_project(root, str(source))
    assert (root / 'configs/extensions/registry.json').read_bytes() == before


def test_build_bakes_explicit_user_extensions_and_selected_plugin(project, monkeypatch):
    root, source = project
    register_project(root, str(source))
    experiment = configure_experiment(root)
    initialize(root)
    archives = []
    # This test qualifies configured base-image/bundle construction; selected
    # metric image composition is qualified independently.
    monkeypatch.setattr('ovlab_benchctl.module_execution.prepare_metric_execution',
        lambda *args, **kwargs: {'evaluation': {'image': 'selected-metrics:local'}})

    def docker(command, **kwargs):
        context = Path(command[-1])
        assert (context / 'external/extensions/example-policy/self/src/registered_policy/plugin.py').is_file()
        for index, value in enumerate(command):
            if value != '--secret':
                continue
            declaration = command[index + 1]
            if declaration.startswith('id=ovlab_plugin_registry,'):
                image_registry = json.loads(Path(declaration.split('src=', 1)[1]).read_text())
                image = command[command.index('--tag') + 1]
                owner = 'example-policy' if image == 'ovlab-policy-example:local' else 'example-benchmark'
                assert set(image_registry['source_identities']) == {owner + '/self'}
            if declaration.startswith('id=ovlab_config_bundle,'):
                archive_path = Path(declaration.split('src=', 1)[1])
                archives.append(archive_path)
                with tarfile.open(archive_path) as archive:
                    assert archive.extractfile('policies/custom.yaml').read().decode().find('plugin://example-policy/policy.yaml') >= 0
                    assert archive.extractfile('plugins/configs/example-policy/policy.yaml')
                    assert archive.extractfile('plugins/projects/example-policy/src/registered_policy/plugin.py')
        return SimpleNamespace(returncode=0)

    plans = build_images(root, config=experiment, runner=docker)
    assert {plan['role'] for plan in plans} == {'example-policy/policy-example', 'example-benchmark/benchmark-example'}
    assert len(plans[0]['config_bundle_sha256']) == 64
    assert 'OVLAB_CONFIG_BUNDLE_SHA256=' + plans[0]['config_bundle_sha256'] in plans[0]['command']
    assert archives and all(not path.exists() for path in archives)
    assert not (root / 'external').exists()
    changed = load(root / 'configs/policies/custom.yaml')
    changed['settings']['checkpoint_id'] = 'another-explicit-checkpoint'
    (root / 'configs/policies/custom.yaml').write_text(dumps(changed))
    preview = build_images(root, config=experiment, dry_run=True)
    assert preview[0]['config_bundle_sha256'] != plans[0]['config_bundle_sha256']


def test_plugin_can_declare_quantization_profiles_without_changing_core(project):
    from ovlab_benchctl.model_deployment import ModelDeployment
    root, source = project
    manifest = json.loads((source / 'extension.json').read_text())
    manifest['providers']['constant']['deployment']['quantization'].append('vendor-int3')
    (source / 'extension.json').write_text(json.dumps(manifest))
    implementation = source / 'src/registered_policy/plugin.py'
    implementation.write_text(implementation.read_text().replace(
        "runtime['quantization'] != 'none'", "runtime['quantization'] not in {'none', 'vendor-int3'}"))
    register_project(root, str(source))
    plan = ModelDeployment(root, environment={}).plan('plugin://example-policy/deployment.yaml', quantization='vendor-int3')
    assert plan.quantization == 'vendor-int3'


def test_bundle_refuses_changed_project_code_before_materializing(project):
    root, source = project
    register_project(root, str(source))
    experiment = configure_experiment(root)
    builder = ConfigBundleBuilder(root)
    bundle = builder.build(experiment, None)
    (source / 'src/registered_policy/runtime.py').write_text('# edited after planning\n')
    with pytest.raises(ValueError, match='changed after bundling'):
        with builder.materialize(bundle):
            pytest.fail('changed code cannot retain the old bundle identity')


def test_flat_layout_plugin_control_code_is_available_in_frozen_worker(project, tmp_path):
    root, source = project
    (source / 'src/registered_policy').rename(source / 'registered_policy')
    (source / 'src').rmdir()
    pyproject = source / 'pyproject.toml'
    pyproject.write_text(pyproject.read_text().replace('where = ["src"]', 'where = ["."]'))
    register_project(root, str(source))
    builder = ConfigBundleBuilder(root)
    bundle = builder.build(configure_experiment(root), None)
    with builder.materialize(bundle) as config:
        worker = tmp_path / 'flat-worker'
        shutil.copytree(config, worker / 'configs')
        env = dict(os.environ, OVLAB_ROOT=str(worker),
                   OVLAB_EXTENSION_REGISTRY=str(worker / 'configs/extensions/registry.json'),
                   PYTHONPATH=os.pathsep.join(str(path) for path in ROOT.glob('code/**/src')))
        script = (
            'from pathlib import Path; from ovlab_benchctl.resolver import ConfigResolver; '
            f'r=ConfigResolver(Path({str(worker / "configs")!r}), repository_root=Path({str(worker)!r})); '
            "r.load_component('plugin://example-policy/policy.yaml','policy'); "
            'import registered_policy.plugin; '
            f'assert Path(registered_policy.plugin.__file__).is_relative_to(Path({str(worker)!r}))'
        )
        result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr


def test_project_check_rejects_missing_declared_configuration_template(project):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest.setdefault('configs', {})['templates'] = {'evaluate': ['missing.yaml']}
    manifest_path.write_text(json.dumps(manifest))
    register_project(root, str(source))
    with pytest.raises(ConfigReferenceError, match='missing its configuration template'):
        check_project(root, 'example-policy')


@pytest.mark.parametrize('operation', ['check', 'load'])
@pytest.mark.parametrize('declared,implementation', [('999','999'), ('999','2'), ('2','999')])
def test_unsupported_policy_api_is_rejected(project, operation, declared, implementation):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['providers']['constant']['api_version'] = declared
    manifest['configs']['templates'] = {}
    manifest_path.write_text(json.dumps(manifest))
    entrypoint = source / 'src/registered_policy/plugin.py'
    entrypoint.write_text(entrypoint.read_text().replace(
        'class ExamplePlugin(PolicyPlugin):', f'class ExamplePlugin(PolicyPlugin):\n    api_version = "{implementation}"'))
    register_project(root, str(source))
    with pytest.raises(ConfigCompatibilityError, match='(unsupported|incompatible).*API'):
        if operation == 'check':
            check_project(root, 'example-policy')
        else:
            plugin_for_type('example_policy', root, provider='plugin:policy:example-policy/constant').implementation


def test_project_check_validates_policy_template_values(project):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    path = source / 'configs/policy.yaml'
    document = load(path)
    document['settings']['runtime']['quantization'] = 'invalid-mode'
    path.write_text(dumps(document))
    register_project(root, str(source))
    with pytest.raises(ConfigSchemaError, match='quantization none'):
        check_project(root, 'example-policy')


def test_project_check_validates_templates_with_custom_category_labels(project):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['configs']['templates'] = {'example':['policy.yaml']}
    manifest_path.write_text(json.dumps(manifest))
    register_project(root, str(source))
    assert check_project(root, 'example-policy')['template_checks'] == [{
        'reference':'plugin://example-policy/policy.yaml', 'kind':'policy', 'complete':True}]


def test_repository_template_checks_do_not_import_runtime_libraries(tmp_path):
    script = '''
import importlib.abc, sys
class RejectRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'libero', 'mujoco', 'robosuite', 'tensorflow', 'ovlab_runner'}:
            raise AssertionError('template check imported runtime library: ' + fullname)
sys.meta_path.insert(0, RejectRuntime())
def reject_io(event, args):
    if event.startswith('socket.') or event in {'subprocess.Popen', 'os.system', 'os.posix_spawn'}:
        raise AssertionError('template check attempted network or process IO: ' + event)
sys.addaudithook(reject_io)
from pathlib import Path
from ovlab_benchctl.plugin_catalog import check_project
root = Path(sys.argv[1])
for project in ('openvla', 'openvla-oft', 'openvla-quic', 'libero'):
    checked = check_project(root, project)
    assert checked['valid'] and not checked['model_loaded']
    assert all(value['complete'] == (project == 'libero') for value in checked['template_checks'])
'''
    from helpers.extension_projects import local_registry
    registry = tmp_path / 'registry.json'
    registry.write_text(json.dumps(local_registry()))
    result = subprocess.run([sys.executable, '-c', script, str(ROOT)], capture_output=True, text=True,
                            env={**os.environ, 'OVLAB_EXTENSION_REGISTRY': str(registry)})
    assert result.returncode == 0, result.stderr


def test_project_check_composes_templates_and_marks_partial_experiments(project):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['configs']['templates']['evaluate'] = ['evaluate.yaml']
    manifest_path.write_text(json.dumps(manifest))
    (source / 'configs/evaluate.yaml').write_text(dumps({
        'schema_version':'0.1.0', 'kind':'experiment',
        'components':{'policy':'plugin://example-policy/policy.yaml'},
        'resources':{'registry':'plugin://example-policy/resources.yaml'}}))
    (source / 'configs/base-policy.yaml').write_text((source / 'configs/policy.yaml').read_text())
    (source / 'configs/policy.yaml').write_text(dumps({
        'schema_version':'0.1.0', 'kind':'policy', 'extends':'base-policy.yaml',
        'settings':{'raw_output':{'enabled':False}}}))
    register_project(root, str(source))
    checks = {entry['kind']:entry for entry in check_project(root, 'example-policy')['template_checks']}
    assert checks['experiment']['complete'] is False
    assert checks['policy']['complete'] is True
    assert checks['deployment']['complete'] is True
    parent = load(source / 'configs/base-policy.yaml')
    parent['settings']['runtime']['quantization'] = 'invalid-mode'
    (source / 'configs/base-policy.yaml').write_text(dumps(parent))
    with pytest.raises(ConfigSchemaError, match='quantization none'):
        check_project(root, 'example-policy')


@pytest.mark.parametrize('components', [{'polciy':'policy.yaml'}, {'policy':42}, {'policy':'missing.yaml'}])
def test_partial_template_check_rejects_invalid_present_fields_and_references(project, components):
    from ovlab_benchctl.plugin_catalog import check_project
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['configs']['templates'] = {'evaluate':['evaluate.yaml']}
    manifest_path.write_text(json.dumps(manifest))
    (source / 'configs/evaluate.yaml').write_text(dumps({
        'schema_version':'0.1.0', 'kind':'experiment', 'components':components}))
    register_project(root, str(source))
    with pytest.raises((ConfigSchemaError, ConfigReferenceError, ValueError)):
        check_project(root, 'example-policy')


def test_plugin_cli_selection_uses_project_identity_not_variant_or_policy_type(project, monkeypatch):
    from ovlab_benchctl.command_parser import build_parser, dispatch
    from ovlab_benchctl.plugin_catalog import check_project, list_projects
    root, source = project
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['providers']['constant']['id'] = 'constant-variant'
    manifest_path.write_text(json.dumps(manifest))
    register_project(root, str(source))
    monkeypatch.setenv('OVLAB_ROOT', str(root))
    assert 'example-policy' in {row['id'] for row in list_projects(root)}
    assert check_project(root, 'example-policy')['model_loaded'] is False
    for invalid in ('constant-variant', 'example_policy'):
        with pytest.raises(ConfigReferenceError, match='unknown extension project'):
            dispatch(build_parser().parse_args(['plugin', 'inspect', invalid]))


def _bind_unacquired_project(root, source):
    initialize(source)
    target = root / 'configs/extensions/registry.json'
    document = json.loads(target.read_text())
    document['projects']['example-policy'] = {'source': {
        'kind': 'git', 'url': source.as_uri(), 'commit': git(source, 'rev-parse', 'HEAD')}}
    document['projects']['unrelated'] = {'source': {
        'kind': 'git', 'url': 'https://example.invalid/unavailable.git', 'commit': 'a' * 40}}
    target.write_text(json.dumps(document))


def test_first_build_acquires_only_selected_remote_project(project):
    root, source = project
    _bind_unacquired_project(root, source)
    initialize(root)
    contexts = []

    def docker(command, **kwargs):
        context = Path(command[-1])
        assert (context / 'external/extensions/example-policy/self/extension.json').is_file()
        contexts.append(context)
        return SimpleNamespace(returncode=0)

    plans = build_images(root, ['example-policy/policy-example'], runner=docker)
    assert [row['role'] for row in plans] == ['example-policy/policy-example']
    assert plans[0]['sources'][0]['selection']['kind'] == 'git'
    assert not (root / 'external').exists()
    assert contexts and all(not path.exists() for path in contexts)
    assert len(list((root / 'plugins/.cache/extensions').iterdir())) == 1
    assert build_images(root, ['example-policy/policy-example'], dry_run=True, offline=True)
    assert build_images(root, ['example-policy/policy-example'], offline=True, runner=docker)


def test_uncached_dry_run_and_offline_build_cannot_silently_build_only_infrastructure(project):
    root, source = project
    _bind_unacquired_project(root, source)
    with pytest.raises(ConfigReferenceError, match='no cached manifest'):
        build_images(root, dry_run=True)
    assert not (root / 'plugins').exists()
    with pytest.raises(ConfigReferenceError, match='unavailable offline|no cached manifest'):
        build_images(root, ['example-policy/policy-example'], offline=True)
    assert not (root / 'external').exists()


def test_configured_build_acquires_explicit_remote_configuration_closure(project, monkeypatch):
    root, source = project
    _bind_unacquired_project(root, source)
    reference = configure_experiment(root)
    initialize(root)
    monkeypatch.setattr('ovlab_benchctl.module_execution.prepare_metric_execution',
        lambda *args, **kwargs: {'evaluation': {'image': 'selected-metrics:local'}})
    plans = build_images(root, config=reference, runner=lambda *args, **kwargs: SimpleNamespace(returncode=0))
    assert {row['role'] for row in plans} == {'example-policy/policy-example', 'example-benchmark/benchmark-example'}
    assert len(list((root / 'plugins/.cache/extensions').iterdir())) == 1
    assert not (root / 'external').exists()


def test_image_controls_keep_git_identities_without_git_or_host_sources(project, tmp_path, monkeypatch):
    from copy import deepcopy
    from ovlab_benchctl.extensions import ExtensionCatalog
    from ovlab_benchctl.extension_sources import prepare_projects
    from ovlab_benchctl.plugin_identity import registered_source_identities
    from ovlab_benchctl.plugin_projects import project_root as runtime_project_root, control_source_root
    from ovlab_benchctl.plugin_sources import managed_source_relative
    root, source = project
    support = tmp_path / 'support'
    support.mkdir()
    (support / 'library.py').write_text('VALUE = 1\n')
    initialize(support)
    manifest_path = source / 'extension.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['sources']['support'] = {'kind': 'git', 'url': support.as_uri(), 'commit': git(support, 'rev-parse', 'HEAD')}
    manifest['providers']['constant']['sources'] = ['support']
    manifest['providers']['constant']['control_sources'] = ['support']
    manifest['builds']['policy-example']['sources'] = ['support']
    manifest_path.write_text(json.dumps(manifest))
    _bind_unacquired_project(root, source)
    prepare_projects(root, ['example-policy'])
    catalog = ExtensionCatalog(root)
    resolved = registry_document(root)
    names = ['example-policy/self', 'example-policy/support']
    resolved['source_identities'] = registered_source_identities(root, names, registry=resolved)
    image = tmp_path / 'image'
    for name in names:
        shutil.copytree(catalog.source_root(name), image / managed_source_relative(name),
                        ignore=shutil.ignore_patterns('.git', '__pycache__'))
    # The original projects are unavailable; runtime has only staged sources.
    shutil.rmtree(root / 'plugins/.cache')
    shutil.rmtree(source)
    shutil.rmtree(support)
    monkeypatch.setattr('ovlab_benchctl.source_checks.git_output',
                        lambda *args, **kwargs: pytest.fail('image control required Git'))
    baked = ExtensionCatalog.from_runtime_registry(image, resolved)
    assert baked.project_root('example-policy') == image / managed_source_relative(names[0])
    assert runtime_project_root('example-policy', image, resolved) == baked.project_root('example-policy')
    assert control_source_root(names[1], image, resolved) == image / managed_source_relative(names[1])
    assert baked.project_sources('example-policy')[names[0]]['kind'] == 'git'
    assert baked.project_sources('example-policy')[names[1]]['commit'] == manifest['sources']['support']['commit']
    invalid = deepcopy(resolved)
    invalid['source_identities'][names[0]]['revision'] = 'f' * 40
    with pytest.raises(ConfigReferenceError, match='no cached manifest'):
        ExtensionCatalog.from_runtime_registry(image, invalid).project_root('example-policy')
