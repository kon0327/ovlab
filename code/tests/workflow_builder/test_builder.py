"""Offline authoring regressions and parity with the actual workflow resolver."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import pytest

from ovlab_benchctl.experiment_workflow import ExperimentWorkflow
from ovlab_benchctl.strict_yaml import loads

ROOT = Path(__file__).resolve().parents[3]
BUILDER = ROOT / 'code/apps/workflow-builder'
NODE = os.environ.get('OVLAB_NODE') or shutil.which('node')


def _planner():
    return ExperimentWorkflow(ROOT, environment={'OVLAB_EXTENSION_REGISTRY': str(ROOT / 'plugins/registry.json')})


def test_checked_in_catalog_matches_pinned_inputs_with_overrides_present(tmp_path):
    env = dict(os.environ, OVLAB_EXTENSION_REGISTRY=str(tmp_path / 'missing-registry.json'),
               PYTHONHASHSEED='123')
    subprocess.run([sys.executable, ROOT / 'deploy/scripts/build-workflow-catalog.py', '--check'],
                   cwd=tmp_path, env=env, check=True)


@pytest.mark.skipif(not NODE, reason='Node.js is needed for browser-core/resolver parity')
def test_exported_repository_workflows_match_the_real_resolver(tmp_path):
    script = r'''
const fs=require('node:fs'),vm=require('node:vm'),C=require('./core.js');
const context={window:{}};
vm.runInNewContext(fs.readFileSync('./catalog.js','utf8'),context);
const catalog=JSON.parse(JSON.stringify(context.window.OVLAB_BUILDER_CATALOG));
console.log(JSON.stringify(catalog.workflows.map(source=>{
 const analysis=C.analyze(source.document,catalog);
 return {ref:source.ref,yaml:C.dumpYaml(source.document),preview:analysis.plan,
   steps:analysis.rows.map(row=>({node:row.path,phase:row.phase})),
   resolved:analysis.entries.flatMap(entry=>['train','evaluate'].filter(phase=>entry.state[phase]?.profile).map(phase=>{
     const resolved=C.resolve(entry,phase,catalog);
     return {path:entry.path,phase,document:resolved.document,components:resolved.components};
   }))};
})));
'''
    result = subprocess.run([NODE, '-e', script], cwd=BUILDER, capture_output=True, text=True, check=True)
    sources = json.loads(result.stdout)
    assert len(sources) == 3
    for index, source in enumerate(sources):
        path = tmp_path / f'workflow-{index}.yaml'
        path.write_text(source['yaml'])
        assert loads(source['yaml'])['kind'] == 'workflow'
        plan = _planner().plan(path)
        assert source['steps'] == plan['steps'], source['ref']
        assert source['preview']['steps'] == plan['steps']
        assert source['preview']['execution'] == plan['execution']
        nodes = {node['path']: node for node in plan['nodes']}
        for node, request in source['preview']['training'].items():
            training = nodes[node]['configuration']['train']['document']
            assert request == {'mode': training['training']['mode'], 'gpu_count': training['resources']['gpu_count']}
        for selected in source['resolved']:
            configuration = nodes[selected['path']]['configuration'][selected['phase']]
            assert selected['document'] == configuration['document'], (source['ref'], selected['path'])
            for kind, component in configuration.get('component_documents', {}).items():
                assert selected['components'][kind] == component['document']


@pytest.fixture(scope='module')
def browser():
    playwright = pytest.importorskip('playwright.sync_api')
    with playwright.sync_playwright() as runtime:
        try:
            instance = runtime.chromium.launch(headless=True)
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip('Install a local Chromium browser with python -m playwright install chromium')
            raise
        yield instance
        instance.close()


@pytest.fixture
def empty_page(browser):
    context = browser.new_context(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
    current = context.new_page()
    errors, remote = [], []
    current.on('pageerror', lambda error: errors.append(str(error)))
    current.on('request', lambda request: remote.append(request.url) if request.url.startswith(('http:', 'https:')) else None)
    current.goto((BUILDER / 'index.html').as_uri())
    current.wait_for_load_state('networkidle')
    yield current
    context.close()
    assert errors == []
    assert remote == [], 'The editor must work without a CDN, backend or network requests'


QUIC = 'plugin://openvla-quic/policy/default.yaml'
LORA = 'plugin://openvla/policy/lora.yaml'
DEMO = 'examples/experiments/plugin-pipeline-smoke.yaml'
LIBERO = 'plugin://libero/benchmark/default.yaml'


@pytest.fixture
def page(empty_page):
    empty_page.select_option('#preset', DEMO)
    return empty_page


def document(page):
    return page.evaluate('OVLABStudio.getDocument()')


def choose(page, path):
    page.locator(f'#outline [data-select="{path}"]').click()


def edit(page, selector, value):
    element = page.locator(selector)
    element.fill(str(value))
    element.press('Tab')


def export_plan(page, tmp_path):
    with page.expect_download() as download:
        page.get_by_role('button', name='Export YAML', exact=True).click()
    target = tmp_path / download.value.suggested_filename
    download.value.save_as(target)
    return _planner().plan(target)


def test_offline_demo_export_uses_its_own_training_checkpoint(page, tmp_path):
    assert page.locator('#plan-count').inner_text() == '2'
    assert page.locator('#validation-status').inner_text() == 'Browser checks passed'
    page.get_by_role('tab', name='Execution plan').click()
    assert page.locator('.plan-table tbody tr').count() == 2
    assert '<root>:train' in page.locator('.plan-table').inner_text()
    plan = export_plan(page, tmp_path)
    evaluation = plan['nodes'][1]['configuration']['evaluate']
    assert evaluation['checkpoint_from'] == ''
    assert plan['steps'] == [{'node': '', 'phase': 'train'}, {'node': 'evaluate-checkpoint', 'phase': 'evaluate'}]


def test_new_model_unlocks_only_registered_capabilities(empty_page, tmp_path):
    page = empty_page
    assert page.locator('#blocks [data-new-model]').input_value() == ''
    assert page.locator('[data-quant], [data-adapter], .benchmark-block').count() == 0
    assert page.locator('#export').is_disabled()
    assert 'config' not in document(page)
    page.click('[data-choose-model="plugin://openvla/policy/default.yaml"]')
    assert page.locator('[data-adapter]').count() == 0
    page.select_option('#blocks [data-new-benchmark]', LIBERO)
    assert len(export_plan(page, tmp_path)['steps']) == 1
    assert page.locator('#blocks [data-quant] option').all_text_contents() == ['Unquantized', '8-bit', '4-bit']
    page.select_option('#blocks [data-model]', LORA)
    page.select_option('#inspector [data-quant]', '8bit')
    page.select_option('#blocks [data-adapter]', 'train')
    assert page.locator('#inspector [data-number=train]').is_visible()
    assert page.locator('#blocks [data-quant]').input_value() == '8bit'
    assert [row['phase'] for row in export_plan(page, tmp_path)['steps']] == ['train', 'evaluate']
    page.select_option('#inspector [data-model]', 'plugin://openvla-oft/policy/default.yaml')
    assert page.locator('[data-adapter], [data-number=train]').count() == 0
    assert 'train' not in document(page)['config']
    assert page.locator('#blocks [data-quant]').input_value() == 'none'
    assert len(export_plan(page, tmp_path)['steps']) == 1
    page.select_option('#blocks [data-model]', QUIC)
    assert page.locator('[data-quant], .sweep').count() == 0
    assert page.locator('#blocks [data-adapter] option').all_text_contents() == ['Train new · QuIC']
    assert page.locator('#blocks .fixed-precision').is_visible()
    assert [row['phase'] for row in export_plan(page, tmp_path)['steps']] == ['train', 'evaluate']


def test_new_benchmark_requires_explicit_selection_and_restores_drafts(empty_page, tmp_path):
    page = empty_page
    page.select_option('#blocks [data-new-model]', 'plugin://openvla-oft/policy/default.yaml')
    pending = document(page)
    assert not pending['config']['evaluate']['patch']['components'].get('benchmark')
    assert page.locator('#blocks [data-new-benchmark]').input_value() == ''
    assert page.locator('#blocks [data-choose-suite]').count() == 1
    assert page.locator('[data-suite], [data-tasks], [data-observation]').count() == 0
    assert page.locator('#export').is_disabled()
    page.reload()
    page.locator('.benchmark-block .block-handle').click(button='right')
    page.get_by_role('menuitem', name='Choose benchmark').click()
    assert page.locator('#inspector h2').inner_text() == 'Choose benchmark'
    page.click(f'#inspector .catalog-model[data-choose-benchmark="{LIBERO}"]')
    assert page.locator('#inspector h2').inner_text() == 'Benchmark settings'
    assert page.locator('#blocks [data-observation]').input_value() != '-2'
    assert len(export_plan(page, tmp_path)['steps']) == 1
    page.click('#undo')
    assert document(page) == pending
    assert page.locator('#export').is_disabled()
    page.click('#redo')
    assert page.locator('#blocks [data-suite]').input_value() == 'libero_10'


def test_benchmark_suites_respect_all_model_bindings(empty_page):
    page = empty_page
    page.select_option('#blocks [data-new-model]', QUIC)
    page.click('#blocks [data-choose-suite="libero_goal"]')
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', LORA)
    assert page.locator('#export').is_disabled()
    assert 'requires LIBERO-10' in page.locator('#issues').inner_text()
    assert page.locator('#blocks [data-suite] option:enabled').count() == 1
    page.select_option('#blocks [data-suite]', 'libero_10')
    assert page.locator('#blocks [data-suite]').is_disabled()
    assert page.locator('#export').is_enabled()
    page.locator('.model-block').last.locator('[data-remove-model]').click()
    assert page.locator('#blocks [data-suite] option').count() == 4


def test_benchmark_observation_supports_a_new_oft_comparison(page, tmp_path):
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', 'plugin://openvla-oft/policy/default.yaml')
    assert page.locator('#blocks .observation-title').inner_text() == 'Observation by model'
    edit(page, '#blocks [data-tasks]', '0,1')
    plan = export_plan(page, tmp_path)
    profiles = []
    for row in plan['nodes']:
        if 'evaluate' in row['execute']:
            benchmark = row['configuration']['evaluate']['component_documents']['benchmark']
            settings = benchmark['document']['settings']
            assert settings['task_indices'] == [0, 1]
            profiles.append(settings['observation']['profile'])
    assert profiles == ['primary_rgb', 'native_oft']


def test_benchmark_suite_shortcuts_and_renderer_keep_the_plan_valid(empty_page, tmp_path):
    page = empty_page
    page.select_option('#blocks [data-new-model]', 'plugin://openvla/policy/default.yaml')
    page.click('#blocks [data-choose-suite="libero_spatial"]')
    assert page.locator('#blocks [data-suite]').input_value() == 'libero_spatial'
    page.click('#inspector .benchmark-advanced summary')
    page.select_option('#inspector [data-renderer]', 'egl')
    assert page.locator('#blocks [data-renderer]').input_value() == 'egl'
    edit(page, '#blocks [data-tasks]', '10')
    assert page.locator('#export').is_disabled()
    edit(page, '#blocks [data-tasks]', '2,5')
    for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
        page.select_option('#blocks [data-suite]', suite)
        plan = export_plan(page, tmp_path)
        evaluation = plan['nodes'][0]['configuration']['evaluate']
        settings = evaluation['component_documents']['benchmark']['document']['settings']
        assert settings['suite'] == suite
        assert settings['task_indices'] == ([2, 5] if suite == 'libero_spatial' else [0])
    page.select_option('#blocks [data-component-ref=benchmark]', 'ovlab://benchmarks/mock.yaml')
    assert 'renderer' not in document(page)['config']['evaluate']['patch'].get('deployment', {})


def test_named_benchmark_tasks_and_suite_are_shared_across_models(page, tmp_path):
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', QUIC)
    page.click('.benchmark-block .block-handle')
    assert page.locator('#blocks [data-suite] option').count() == 4
    page.select_option('#inspector [data-suite]', 'libero_goal')
    page.click('#blocks .task-chooser summary')
    assert 'open the middle drawer' in page.locator('#blocks .benchmark-task-list').inner_text()
    page.locator('#blocks [data-benchmark-task="2"]').check()
    assert page.locator('#blocks .benchmark-task-list').is_visible()
    assert page.locator('#inspector [data-tasks]').input_value() == '0,2'
    edit(page, '#inspector [data-number="rollouts_per_task"]', 3)
    assert '12 total' in page.locator('#blocks .episode-count').inner_text()
    plan = export_plan(page, tmp_path)
    evaluations = [row['configuration']['evaluate'] for row in plan['nodes'] if 'evaluate' in row['execute']]
    assert len(evaluations) == 2
    for evaluation in evaluations:
        settings = evaluation['component_documents']['benchmark']['document']['settings']
        assert settings['suite'] == 'libero_goal'
        assert settings['task_indices'] == [0, 2]
        assert evaluation['compatibility']['episodes'] == 6
    page.click('#blocks [data-choose-tasks="all"]')
    assert page.locator('#inspector [data-tasks]').input_value() == 'all'
    page.click('#blocks [data-choose-tasks="0"]')
    assert page.locator('#inspector [data-tasks]').input_value() == '0'
    page.select_option('#blocks [data-component-ref=benchmark]', 'ovlab://benchmarks/mock.yaml')
    assert page.locator('[data-suite], [data-tasks], [data-renderer], [data-observation]').count() == 0
    for branch in document(page)['children']:
        assert 'benchmark' not in branch['config']['evaluate'].get('component_patches', {})
    page.click('#undo')
    assert page.locator('#blocks [data-suite]').input_value() == 'libero_goal'


def test_comparison_picker_is_transient_and_preserves_the_benchmark(page, tmp_path):
    edit(page, '#blocks [data-tasks]', '0,1')
    original = document(page)
    page.locator('.model-block .block-handle').click(button='right')
    page.get_by_role('menuitem', name='Add model').click()
    assert document(page) == original
    assert page.locator('#blocks [data-new-model]').input_value() == ''
    assert page.locator('.model-block.selected [data-adapter], .model-block.selected [data-quant]').count() == 0
    assert page.locator('#export').is_disabled()
    page.get_by_role('button', name='Cancel', exact=True).click()
    assert page.locator('.model-block').count() == 1
    assert document(page) == original
    page.click('#compare')
    page.click(f'#inspector [data-choose-model="{LORA}"]')
    assert page.locator('.model-block.selected [data-adapter]').input_value() == 'profile'
    assert page.locator('#blocks [data-tasks]').input_value() == '0,1'
    assert [step['phase'] for step in export_plan(page, tmp_path)['steps']] == ['train', 'evaluate', 'evaluate']
    page.click('#undo')
    assert document(page) == original
    assert page.locator('[data-new-model]').count() == 0


def test_inspector_distinguishes_blocks_and_root_from_no_selection(page):
    title = page.locator('#inspector h2')
    workers = page.locator('#inspector [data-field="execution.max_workers"]')
    original = document(page)
    assert title.inner_text() == 'Experiment settings'
    assert workers.is_visible()
    page.click('.model-block .block-handle')
    assert title.inner_text() == 'Model settings'
    assert page.locator('#inspector [data-model]').is_visible()
    assert page.locator('#inspector [data-tasks]').count() == 0
    assert workers.count() == 0
    page.locator('.benchmark-block .block-handle').press('Enter')
    assert title.inner_text() == 'Benchmark settings'
    assert page.locator('#inspector [data-model]').count() == 0
    assert page.locator('#inspector [data-tasks]').is_visible()
    page.click('.target-block [data-select]')
    assert title.inner_text() == 'Run target settings'
    page.locator('#blocks').click(position={'x': 6, 'y': 6})
    assert title.inner_text() == 'Experiment settings'
    assert page.locator('.block.selected').count() == 0
    page.click('#tab-builder')
    page.click('.node-card[data-select=""]')
    assert title.inner_text() == 'Node settings'
    assert workers.count() == 0
    assert page.locator('#node-id').input_value() == original['id']
    page.click('[data-clear-selection]')
    assert workers.is_visible()
    page.click('.node-card[data-select="evaluate-checkpoint"]')
    assert page.locator('#node-id').input_value() == 'evaluate-checkpoint'
    page.locator('#canvas-scroll').click(position={'x': 6, 'y': 6})
    assert title.inner_text() == 'Experiment settings'
    assert page.locator('[aria-selected=true].outline-row, .node-card.selected').count() == 0
    assert document(page) == original


def test_block_properties_follow_edited_model_and_shared_benchmark(page, tmp_path):
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', QUIC)
    first = document(page)['children'][0]
    edit(page, '#inspector [data-number=train]', 17)
    assert document(page)['children'][0] == first
    assert page.locator('.model-block.selected [data-number=train]').input_value() == '17'
    page.reload()
    assert page.locator('#inspector [data-number=train]').input_value() == '17'
    edit(page, '#blocks [data-tasks]', '0,1')
    assert page.locator('#inspector [data-tasks]').input_value() == '0,1'
    edit(page, '#inspector [data-number=rollouts_per_task]', 3)
    assert page.locator('#blocks [data-number=rollouts_per_task]').input_value() == '3'
    plan = export_plan(page, tmp_path)
    assert [row['configuration']['evaluate']['compatibility']['episodes']
            for row in plan['nodes'] if 'evaluate' in row['execute']] == [6, 6]
    page.click('#undo')
    assert page.locator('.benchmark-block.selected').is_visible()
    page.keyboard.press('Escape')
    assert page.locator('#inspector h2').inner_text() == 'Experiment settings'


def test_block_comparison_preserves_handoffs_and_shared_benchmark(page, tmp_path):
    assert page.locator('#tab-blocks').get_attribute('aria-selected') == 'true'
    assert page.locator('#run').is_disabled()
    before = document(page)
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', QUIC)
    assert page.locator('.model-block').count() == 2
    edit(page, '#blocks [data-number="rollouts_per_task"]', 3)
    plan = export_plan(page, tmp_path)
    assert plan['execution']['max_workers'] == 1
    assert [s['node'] for s in plan['steps'] if s['phase'] == 'train'] == ['model-1', 'model-2']
    for row in plan['nodes']:
        if 'evaluate' in row['execute']:
            config = row['configuration']['evaluate']
            assert row['path'].startswith(config['checkpoint_from'] + '/')
            assert config['compatibility']['episodes'] == 3
    page.click('#undo')
    page.click('#undo')
    assert document(page) == before


def test_precision_sweep_and_layout_stay_separate(empty_page, tmp_path):
    page = empty_page
    page.select_option('#preset', 'examples/experiments/openvla-eval.yaml')
    before = document(page)
    with page.expect_download() as save:
        page.click('#save-layout')
    assert save.value.suggested_filename.endswith('.studio.json')
    assert document(page) == before
    page.click('.sweep summary')
    page.click('[data-sweep]')
    assert page.locator('.model-block').count() == 3
    plan = export_plan(page, tmp_path)
    assert [row['configuration']['evaluate']['component_documents']['policy']['document']
            ['settings']['runtime']['quantization'] for row in plan['nodes'][1:]] == ['none', '8bit', '4bit']
    assert plan['execution']['max_workers'] == 1


def test_rebuild_openvla_from_blocks_matches_entire_plan(page, tmp_path):
    page.select_option('#blocks [data-model]', 'plugin://openvla/policy/lora.yaml')
    for mode in ('8bit', 'none'):
        page.select_option('#blocks [data-quant]', mode)
    for count, tasks in ((2, '0,1'), (1, '0')):
        edit(page, '#blocks [data-number="rollouts_per_task"]', count)
        edit(page, '#blocks [data-tasks]', tasks)
    actual = export_plan(page, tmp_path)
    expected = _planner().plan('openvla-eval')
    assert actual == {**expected, 'spec': actual['spec']}


def test_model_change_reselects_the_declared_observation_and_adapter(page, tmp_path):
    models = '#blocks [data-model]'
    page.select_option(models, 'plugin://openvla-oft/policy/default.yaml')
    expected = _planner().plan('openvla-oft-eval')
    actual = export_plan(page, tmp_path)
    assert actual == {**expected, 'spec': actual['spec']}
    page.select_option(models, 'plugin://openvla-quic/policy/default.yaml')
    result = export_plan(page, tmp_path)
    assert result['steps'] == _planner().plan('plugin-pipeline-smoke')['steps']
    assert result['nodes'][1]['configuration']['evaluate']['checkpoint_from'] == ''


def test_model_change_preserves_custom_workflow_and_benchmark(page):
    edit(page, '[data-field="name"]', 'Custom evaluation')
    edit(page, '#blocks [data-tasks]', '2,3')
    before = document(page)
    page.select_option('#blocks [data-model]', 'plugin://openvla/policy/lora.yaml')
    after = document(page)
    assert (after['id'], after['name']) == (before['id'], before['name'])
    assert after['config']['evaluate']['patch']['experiment']['tags'] == ['openvla', 'smoke']
    assert page.locator('#blocks [data-tasks]').input_value() == '2,3'
    page.click('#undo')
    assert document(page) == before


@pytest.fixture
def connected(browser, tmp_path):
    from ovlab_benchctl.workflow_server import Studio
    environment = {'OVLAB_EXTENSION_REGISTRY': str(ROOT / 'plugins/registry.json'),
                   'OVLAB_DATA_ROOT': str(tmp_path)}
    with Studio(ROOT, environment=environment) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        context = browser.new_context()
        try:
            page = context.new_page()
            yield page, server
        finally:
            context.close()
            server.shutdown()
            thread.join()


def connect(page, server):
    page.goto(server.origin + '/#' + server.token)
    page.locator('#run:enabled').wait_for()
    page.select_option('#preset', DEMO)
    assert '#' not in page.url


def test_model_adapters_follow_registered_checkpoint_methods(connected, monkeypatch):
    page, server = connected
    lora, quic, unknown = ('checkpoint-' + digit * 32 for digit in 'abc')
    monkeypatch.setattr(server, 'checkpoints', lambda: [
        {'checkpoint_id': lora, 'method': 'lora'},
        {'checkpoint_id': quic, 'method': 'quic'},
        {'checkpoint_id': unknown, 'method': None},
    ])
    connect(page, server)
    adapter = page.locator('#blocks [data-adapter]')
    values = 'e => Array.from(e.options, o => o.value)'
    assert adapter.evaluate(values) == ['train', quic]
    adapter.select_option(quic)
    assert document(page)['config']['evaluate']['checkpoint'] == quic
    assert page.locator('#blocks [data-number=train]').count() == 0
    page.select_option('#blocks [data-model]', LORA)
    assert adapter.evaluate(values) == ['profile', 'train', lora]
    assert 'checkpoint' not in document(page)['config']['evaluate']


def test_connected_planning_requires_confirmation_and_preserves_yaml(connected, monkeypatch):
    page, server = connected
    received = []

    def capture(plan, **kwargs):
        received.append((plan, kwargs))
        return {'job_id': 'a' * 32}

    monkeypatch.setattr(server.jobs, 'start', capture)
    connect(page, server)
    page.click('#run')
    page.locator('#start-run:enabled').wait_for()
    assert 'template' in page.locator('#run-plan').inner_text()
    assert not received
    with page.expect_response('**/api/start') as response:
        page.click('#start-run')
    assert response.value.ok
    plan, options = received[0]
    assert options['studio'] is True and options['document'] == document(page)
    assert plan['nodes'] == _planner().plan('plugin-pipeline-smoke')['nodes']


def test_blocks_reject_incompatible_observation_and_insufficient_vram(connected, tmp_path, monkeypatch):
    page, server = connected
    target = ROOT / 'examples/targets/workstation.yaml'
    monkeypatch.setattr('ovlab_benchctl.workflow_server.target_files', lambda root: {'workstation': target})
    # Exercise the actual admission check without requiring an NVIDIA device on CI.
    probe = tmp_path / 'nvidia-smi'
    probe.write_text('#!/bin/sh\necho 16384\n')
    probe.chmod(0o700)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    connect(page, server)
    page.select_option('#blocks [data-model]', 'plugin://openvla-oft/policy/default.yaml')
    page.select_option('#blocks [data-observation]', '-2')
    page.click('#run')
    page.locator('#run-error:not(:empty)').wait_for()
    assert page.locator('#start-run').is_disabled()
    page.keyboard.press('Escape')
    page.locator('#blocks svg g.bad').wait_for(state='attached')
    assert 'proprioception' in page.locator('.wire-label.bad').inner_text()
    page.select_option('#blocks [data-model]', 'plugin://openvla/policy/lora.yaml')
    original = document(page)
    page.click('.target-block .block-handle')
    page.select_option('#inspector [data-target]', 'workstation')
    assert page.locator('#blocks [data-target]').input_value() == 'workstation'
    assert document(page) == original
    page.click('#run')
    page.locator('#start-run:enabled').wait_for()
    expected = _planner().plan('openvla-eval')['nodes'][0]['configuration']['evaluate']
    assert expected['compatibility']['scientific_config_hash'] in page.locator('#run-plan').inner_text()
    page.locator('#blocks svg g.good').wait_for(state='attached')
    with page.expect_response('**/api/start') as response:
        page.click('#start-run')
    assert response.value.status == 400
    page.locator('#run-error:not(:empty)').wait_for()
    assert '16.000 GiB free, requires 18 GiB' in page.locator('#run-error').inner_text()
    assert page.locator('#start-run').is_disabled()
    assert not server.jobs.list() and not server.jobs.runs.exists()


def test_unsupported_pair_stays_editable_in_blocks(connected):
    page, server = connected
    server.catalog['slots']['plugin:policy:openvla/lora']['quantization'] = ['none', '8bit']
    connect(page, server)
    page.select_option('#blocks [data-model]', 'plugin://openvla/policy/lora.yaml')
    assert page.locator('#blocks [data-quant] option').all_text_contents() == ['Unquantized', '8-bit']
    page.select_option('#blocks [data-component-ref="benchmark"]', 'ovlab://benchmarks/mock.yaml')
    assert page.locator('#tab-blocks').get_attribute('aria-selected') == 'true'
    page.click('#run')
    page.locator('#run-error:not(:empty)').wait_for(timeout=10000)
    assert page.locator('#start-run').is_disabled()
    page.keyboard.press('Escape')
    assert 'mock' in page.locator('.wire-label.bad').inner_text()
    assert not server.jobs.list()
    page.click('#undo')
    page.click('#run')
    page.locator('#start-run:enabled').wait_for()
    assert 'compatible' in page.locator('#run-plan').inner_text()


def test_graphical_build_rename_move_undo_and_export_keep_handoff(empty_page, tmp_path):
    page = empty_page
    page.get_by_role('button', name='New', exact=True).click()
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="handoff"]').click()
    assert page.locator('#tab-blocks').is_disabled()
    assert page.locator('#view-builder').is_visible()
    edit(page, '#node-id', 'adaptation')
    assert document(page)['children'][0]['children'][0]['config']['evaluate']['checkpoint_from'] == 'adaptation'
    choose(page, '')
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="group"]').click()
    edit(page, '#node-id', 'models')
    choose(page, 'adaptation')
    page.locator('#node-parent').select_option('models')
    model = document(page)
    assert model['children'][0]['children'][0]['children'][0]['config']['evaluate']['checkpoint_from'] == 'models/adaptation'
    page.get_by_role('button', name='Undo', exact=True).click()
    assert document(page)['children'][0]['id'] == 'adaptation'
    page.get_by_role('button', name='Redo', exact=True).click()
    assert page.locator('#inspector .inspector-header p').inner_text() == 'models/adaptation'
    plan = export_plan(page, tmp_path)
    assert [step['node'] for step in plan['steps']] == ['models/adaptation', 'models/adaptation/evaluate-checkpoint']


def test_duplicate_parent_execution_has_actionable_warning(page):
    page.locator('#inspector [data-execute="evaluate"]').check()
    assert page.locator('#plan-count').inner_text() == '3'
    assert 'same evaluation' in page.locator('#issues').inner_text()
    page.locator('#inspector [data-execute="evaluate"]').uncheck()
    assert 'same evaluation' not in page.locator('#issues').inner_text()
    assert page.locator('#plan-count').inner_text() == '2'


def test_quic_options_and_invalid_advanced_patch_block_export(page):
    choose(page, 'evaluate-checkpoint')
    quantization = page.locator('[data-select-field$=".quantization"]')
    assert quantization.locator('option[value="4bit"]').count() == 0
    page.locator('details[data-section="advanced"] summary').click()
    config = document(page)['children'][0].get('config', {})
    config.setdefault('evaluate', {}).setdefault('component_patches', {})['policy'] = {'settings': {'runtime': {'quantization': '4bit'}}}
    page.locator('#advanced-config').fill(json.dumps(config))
    page.get_by_role('button', name='Apply local configuration', exact=True).click()
    assert 'Unsupported inference quantization' in page.locator('#issues').inner_text()
    assert page.get_by_role('button', name='Export YAML', exact=True).is_disabled()
    page.get_by_role('button', name='Undo', exact=True).click()
    assert not page.get_by_role('button', name='Export YAML', exact=True).is_disabled()


def test_yaml_import_preserves_advanced_fields_and_rejects_duplicate_keys(page, tmp_path):
    before = document(page)
    page.get_by_role('tab', name='YAML', exact=True).click()
    page.locator('#yaml-source').fill('id: one\nid: two\n')
    page.get_by_role('button', name='Apply source', exact=True).click()
    assert 'Duplicate key' in page.locator('#source-error').inner_text()
    assert document(page) == before
    before['config']['train']['patch']['training'].update(max_steps=2, seed=19)
    before['name'] = '<img src=x onerror="window.polluted=true">'
    page.locator('#yaml-source').fill(json.dumps(before))
    page.get_by_role('button', name='Apply source', exact=True).click()
    assert page.locator('#workflow-title').inner_text() == before['name']
    assert page.locator('#workflow-title img').count() == 0
    assert not page.evaluate('Boolean(window.polluted)')
    plan = export_plan(page, tmp_path)
    training = plan['nodes'][0]['configuration']['train']['document']['training']
    assert training['seed'] == 19 and training['max_steps'] == 2


@pytest.mark.parametrize('width', [390, 768, 1440])
def test_responsive_views_fit_and_support_keyboard_tabs(page, width):
    page.set_viewport_size({'width': width, 'height': 900})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.get_by_role('tab', name='Builder', exact=True).focus()
    page.keyboard.press('ArrowRight')
    assert page.get_by_role('tab', name='Execution plan').get_attribute('aria-selected') == 'true'
    page.get_by_role('tab', name='YAML', exact=True).click()
    assert page.locator('#yaml-source').is_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')


def test_import_file_and_local_draft_restore_without_a_server(empty_page, tmp_path):
    page = empty_page
    source = ROOT / 'examples/experiments/openvla-eval.yaml'
    page.locator('#import-file').set_input_files(source)
    page.wait_for_function("OVLABStudio.getDocument().id === 'openvla-eval-smoke'")
    assert document(page)['id'] == 'openvla-eval-smoke'
    edit(page, '[data-field="name"]', 'Local draft')
    page.reload()
    assert document(page)['name'] == 'Local draft'
    assert export_plan(page, tmp_path)['steps'] == [{'node': '', 'phase': 'evaluate'}]


def test_unapplied_local_json_survives_navigation_and_reload(page, tmp_path):
    choose(page, 'evaluate-checkpoint')
    page.locator('details[data-section="advanced"] summary').click()
    draft = json.dumps({'evaluate': {'component_patches': {'protocol': {'execution': {'maximum_episode_steps': 5}}}}})
    page.locator('#advanced-config').fill(draft)
    assert page.get_by_role('button', name='Export YAML', exact=True).is_disabled()
    choose(page, '')
    page.get_by_role('tab', name='YAML', exact=True).click()
    assert page.locator('#yaml-source').get_attribute('readonly') is not None
    page.reload()
    assert page.locator('#draft-notice').is_visible()
    page.get_by_role('button', name='Open draft', exact=True).click()
    assert page.locator('#advanced-config').input_value() == draft
    assert page.locator('#inspector .inspector-header p').inner_text() == 'evaluate-checkpoint'
    page.get_by_role('button', name='Apply local configuration', exact=True).click()
    assert not page.locator('#draft-notice').is_visible()
    plan = export_plan(page, tmp_path)
    assert plan['nodes'][1]['configuration']['evaluate']['component_documents']['protocol']['document']['execution']['maximum_episode_steps'] == 5


def test_unapplied_yaml_survives_tabs_reload_and_node_selection(page, tmp_path):
    before = document(page)
    source = {**before, 'name': 'Recovered source draft'}
    page.get_by_role('tab', name='YAML', exact=True).click()
    page.locator('#yaml-source').fill(json.dumps(source))
    page.get_by_role('tab', name='Builder', exact=True).click()
    choose(page, 'evaluate-checkpoint')
    assert page.locator('#node-id').is_disabled()
    assert document(page) == before
    page.reload()
    page.get_by_role('button', name='Open draft', exact=True).click()
    assert json.loads(page.locator('#yaml-source').input_value())['name'] == 'Recovered source draft'
    page.get_by_role('button', name='Apply source', exact=True).click()
    assert export_plan(page, tmp_path)['name'] == 'Recovered source draft'


def test_pending_json_error_remains_editable_and_can_be_discarded(page):
    page.locator('details[data-section="advanced"] summary').click()
    page.locator('#advanced-config').fill('{')
    page.get_by_role('button', name='Apply local configuration', exact=True).click()
    assert page.locator('#advanced-error').is_visible()
    assert page.locator('#advanced-config').is_editable()
    page.get_by_role('button', name='Discard edits', exact=True).last.click()
    assert not page.get_by_role('button', name='Export YAML', exact=True).is_disabled()
    assert page.locator('#draft-notice').is_hidden()


def test_one_pointer_click_after_typing_commits_and_activates_the_target(page, tmp_path):
    name = page.locator('[data-field="name"]')
    name.fill('Edited before clicking a phase')
    box = page.locator('[data-execute="evaluate"]').bounding_box()
    page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
    assert document(page)['name'] == 'Edited before clicking a phase'
    assert document(page)['execute'] == ['train', 'evaluate']
    page.locator('[data-field="name"]').fill('Edited before selecting a node')
    card = page.locator('.node-card[data-select="evaluate-checkpoint"]').bounding_box()
    page.mouse.click(card['x'] + card['width']/2, card['y'] + card['height']/2)
    assert page.locator('#inspector .inspector-header p').inner_text() == 'evaluate-checkpoint'
    assert document(page)['name'] == 'Edited before selecting a node'
    page.locator('#issues [data-fix="remove-evaluate"]').click()
    assert document(page)['execute'] == ['train']
    assert len(export_plan(page, tmp_path)['steps']) == 2


def test_new_evaluation_uses_the_nearest_quic_training_context(page, tmp_path):
    page.locator('details[data-section="advanced"] summary').click()
    page.locator('#advanced-config').fill(json.dumps({'train': document(page)['config']['train']}))
    page.get_by_role('button', name='Apply local configuration', exact=True).click()
    # The existing child now needs a profile; the newly added child gets one
    # from its training context and binds to the root rather than choosing LoRA.
    choose(page, 'evaluate-checkpoint')
    page.get_by_role('button', name='Delete node', exact=True).click()
    page.locator('#confirm-dialog').get_by_role('button', name='Delete subtree', exact=True).click()
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="evaluate"]').click()
    evaluation = document(page)['children'][0]['config']['evaluate']
    assert evaluation['profile'] == 'plugin://openvla-quic/evaluate/default.yaml'
    assert evaluation['checkpoint_from'] == ''
    assert export_plan(page, tmp_path)['steps'][-1]['phase'] == 'evaluate'


def test_escape_does_not_repeat_a_previous_delete_confirmation(empty_page):
    page = empty_page
    page.get_by_role('button', name='New', exact=True).click()
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="group"]').click()
    page.get_by_role('button', name='Duplicate node', exact=True).click()
    page.get_by_role('button', name='Delete node', exact=True).click()
    page.locator('#confirm-dialog').get_by_role('button', name='Delete subtree', exact=True).click()
    choose(page, 'group')
    page.get_by_role('button', name='Delete node', exact=True).click()
    page.keyboard.press('Escape')
    assert [node['id'] for node in document(page)['children']] == ['group']


def test_task_shortcuts_and_invalid_component_types_are_recoverable(page, tmp_path):
    page.locator('[data-task-action="first-two"]').click()
    assert len(document(page)['config']['train']['patch']['dataset']['partition']['groups']) == 2
    choose(page, 'evaluate-checkpoint')
    page.locator('[data-eval-tasks="0,1"]').click()
    page.locator('details[data-section="advanced"] summary').click()
    config = document(page)['children'][0]['config']
    config['evaluate']['component_patches']['policy'] = {'type': 7}
    page.locator('#advanced-config').fill(json.dumps(config))
    page.get_by_role('button', name='Apply local configuration', exact=True).click()
    assert 'Unknown policy type' in page.locator('#issues').inner_text()
    assert page.get_by_role('button', name='Export YAML', exact=True).is_disabled()
    page.get_by_role('button', name='Undo', exact=True).click()
    plan = export_plan(page, tmp_path)
    assert plan['nodes'][1]['configuration']['evaluate']['component_documents']['benchmark']['document']['settings']['task_indices'] == [0, 1]


def test_mobile_new_and_edit_node_controls_are_reachable(empty_page):
    page = empty_page
    page.set_viewport_size({'width': 390, 'height': 850})
    assert page.get_by_role('button', name='New', exact=True).is_visible()
    page.get_by_role('button', name='New', exact=True).click()
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="handoff"]').click()
    page.get_by_role('button', name='Edit node ↓', exact=True).click()
    assert page.locator('#node-id').evaluate('element => element === document.activeElement')
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')


def test_cycle_plan_keeps_blocked_phases_and_honest_counts(page):
    source = document(page)
    source['depends_on'] = [{'node': 'evaluate-checkpoint', 'phase': 'evaluate'}]
    page.get_by_role('tab', name='YAML', exact=True).click()
    page.locator('#yaml-source').fill(json.dumps(source))
    page.get_by_role('button', name='Apply source', exact=True).click()
    page.get_by_role('tab', name='Execution plan').click()
    assert page.locator('#plan-count').inner_text() == '2'
    assert page.locator('.plan-table tbody tr').count() == 2
    assert page.locator('.plan-table').inner_text().count('Blocked by dependencies') == 2
    assert page.get_by_role('button', name='Export YAML', exact=True).is_disabled()


def test_inherited_lora_handoff_creates_matching_training_and_evaluation(page, tmp_path):
    training = document(page)['config']['train']
    training['profile'] = 'plugin://openvla/train/default.yaml'
    # The source recipe declares a QuIC-specific host normalization override.
    del training['patch']['training']['normalization']
    source = {'schema_version': 'ovlab.experiment/v1', 'kind': 'workflow', 'id': 'lora-branches',
              'name': 'LoRA branches', 'execution': {'max_workers': 1}, 'reporting': document(page)['reporting'],
              'config': {'train': training}}
    page.get_by_role('tab', name='YAML', exact=True).click()
    page.locator('#yaml-source').fill(json.dumps(source))
    page.get_by_role('button', name='Apply source', exact=True).click()
    page.get_by_role('tab', name='Builder', exact=True).click()
    page.get_by_role('button', name='Add child node', exact=True).first.click()
    page.locator('[data-template="handoff"]').click()
    assert document(page)['children'][0]['id'] == 'train-evaluate'
    plan = export_plan(page, tmp_path)
    assert plan['steps'] == [{'node': 'train-evaluate', 'phase': 'train'}, {'node': 'train-evaluate/evaluate-checkpoint', 'phase': 'evaluate'}]
    assert plan['nodes'][2]['configuration']['evaluate']['checkpoint_from'] == 'train-evaluate'


def test_replacing_then_undoing_restores_the_unapplied_source_draft(page):
    original = document(page)
    page.get_by_role('tab', name='YAML', exact=True).click()
    text = json.dumps({**original, 'name': 'Still a draft'})
    page.locator('#yaml-source').fill(text)
    page.get_by_role('button', name='New', exact=True).click()
    page.keyboard.press('Escape')
    assert document(page) == original
    assert page.locator('#yaml-source').input_value() == text
    page.get_by_role('button', name='New', exact=True).click()
    page.locator('#confirm-dialog').get_by_role('button', name='Replace workflow', exact=True).click()
    page.wait_for_function("OVLABStudio.getDocument().id === 'new-experiment'")
    assert document(page)['id'] == 'new-experiment'
    page.get_by_role('button', name='Undo', exact=True).click()
    assert document(page) == original
    page.get_by_role('button', name='Open draft', exact=True).click()
    assert page.locator('#yaml-source').input_value() == text


def test_large_tree_can_be_panned_and_navigated_without_changing_the_workflow(page):
    original = document(page)
    original['execute'] = []
    evaluation = original['children'][0]
    original['config']['evaluate']['checkpoint_from'] = 'adaptation'
    original['children'] = [{'id': 'adaptation', 'execute': ['train'],
                             'children': [{**evaluation, 'id': f'task-{index}'} for index in range(8)]}]
    page.get_by_role('tab', name='YAML', exact=True).click()
    page.locator('#yaml-source').fill(json.dumps(original))
    page.get_by_role('button', name='Apply source', exact=True).click()
    page.get_by_role('tab', name='Builder', exact=True).click()
    assert page.locator('#plan-count').inner_text() == '9'
    root = page.locator('#outline [data-select=""]')
    root.focus()
    page.keyboard.press('ArrowRight')
    page.keyboard.press('ArrowRight')
    assert page.locator('#inspector .inspector-header p').inner_text() == 'adaptation/task-0'
    page.keyboard.press('ArrowLeft')
    assert page.locator('#inspector .inspector-header p').inner_text() == 'adaptation'
    area = page.locator('#canvas-scroll')
    area.evaluate('element => element.scrollTop = 100')
    bounds = area.bounding_box()
    before = area.evaluate('element => element.scrollTop')
    page.mouse.move(bounds['x'] + 10, bounds['y'] + 180)
    page.mouse.down()
    page.mouse.move(bounds['x'] + 10, bounds['y'] + 60, steps=4)
    page.mouse.up()
    assert area.evaluate('element => element.scrollTop') > before
    assert page.locator('#inspector .inspector-header p').inner_text() == 'adaptation'
    page.get_by_role('button', name='Fit', exact=True).click()
    assert int(page.locator('#zoom-label').inner_text().strip('%')) <= 100
    assert document(page) == original
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')


def test_private_editor_stays_offline_and_drafts_do_not_cross_catalogs(page, studio_checkout, tmp_path):
    root, generator = studio_checkout
    personal = root / 'experiments/workflows/personal.yaml'
    example = root / 'examples/experiments' / generator.EXAMPLES[0]
    personal.write_text(example.read_text().replace('Public', 'Private marker'))
    output = tmp_path / 'private studio'
    generator.main(['--private', str(output)], root=root)
    initial = document(page)
    page.goto((output / 'index.html').as_uri())
    assert document(page)['reporting']['config']
    assert 'Private' in page.locator('#catalog-summary').inner_text()
    page.locator('#preset').select_option('experiments/workflows/personal.yaml')
    page.wait_for_function('OVLABStudio.getDocument().name === "Private marker"')
    page.reload()
    assert document(page)['name'] == 'Private marker'
    page.goto((BUILDER / 'index.html').as_uri())
    assert document(page) == initial
    assert 'Private marker' not in page.content()


@pytest.mark.parametrize('mode', ['ptq', 'qat'])
def test_quantized_training_cannot_be_exported_as_full_training(empty_page, mode):
    page = empty_page
    source = page.evaluate('ref => OVLAB_BUILDER_CATALOG.workflows.find(row => row.ref === ref).document', DEMO)
    source['config']['train']['patch']['training']['mode'] = mode
    page.evaluate('source => OVLABStudio.load(source)', source)
    assert page.locator('#export').is_disabled()
    assert 'PTQ' in page.locator('#issues').inner_text()
    assert document(page) == source


def test_pages_preview_exports_yaml_without_a_local_backend(browser, tmp_path):
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import runpy

    root = tmp_path / 'public'
    build = runpy.run_path(str(ROOT / 'deploy/scripts/build-pages.py'))['build']
    build(ROOT, root / 'ovlab', 'a' * 40)
    handler = partial(SimpleHTTPRequestHandler, directory=root)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda req: errors.append(req.url) if '/api/' in req.url else None)
        try:
            page.goto(f'http://127.0.0.1:{server.server_port}/ovlab/')
            for width in (320, 541, 768, 1440):
                page.set_viewport_size({'width': width, 'height': 900})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), width
            page.get_by_role('tab', name='Workflow Studio').focus()
            page.keyboard.press('ArrowRight')
            assert page.get_by_role('tabpanel', name='Playground').is_visible()
            page.get_by_role('link', name='Open Workflow Studio').click()
            page.locator('#blocks [data-model]').first.wait_for()
            assert page.locator('#run').is_disabled()
            assert page.locator('#export').is_disabled()
            page.select_option('#blocks [data-new-model]', QUIC)
            page.click(f'#blocks .catalog-model[data-choose-benchmark="{LIBERO}"]')
            plan = export_plan(page, tmp_path)
            assert [step['phase'] for step in plan['steps']] == ['train', 'evaluate']
            assert not errors
        finally:
            page.close()
            server.shutdown()
            thread.join()


def test_blocks_menu_copies_the_clicked_model_and_preserves_its_binding(page, tmp_path):
    page.click('#compare')
    page.select_option('#blocks [data-new-model]', QUIC)
    second = page.locator('.model-block').nth(1)
    edit(page, '.model-block:nth-child(2) [data-number=train]', 17)
    assert second.locator('[data-number=train]').input_value() == '17'
    first = page.locator('.model-block').first
    first.locator('.block-handle').click(button='right')
    page.get_by_role('menuitem', name='Duplicate model 1').click()
    children = document(page)['children']
    assert [item['id'] for item in children] == ['model-1', 'model-2', 'model-3']
    assert children[2]['config']['train'] == children[0]['config']['train'] != children[1]['config']['train']
    assert children[2]['config']['evaluate']['checkpoint_from'] == 'model-3'
    assert page.locator('.model-block').last.locator('[data-model]').evaluate('e => e === document.activeElement')
    plan = export_plan(page, tmp_path)
    assert len(plan['steps']) == 6
    page.click('#undo')
    assert page.locator('.model-block').count() == 2


def test_builder_menu_targets_card_without_changing_selection_on_cancel(page):
    page.click('#tab-builder')
    card = page.locator('.node-card[data-select="evaluate-checkpoint"]')
    original = document(page)
    card.click(button='right')
    assert 'Add child to evaluate-checkpoint' in page.locator('#insert-menu').inner_text()
    page.keyboard.press('Escape')
    assert page.locator('#insert-menu').is_hidden()
    assert card.evaluate('e => e === document.activeElement')
    assert page.locator('.node-card.selected').count() == 0
    assert page.locator('#inspector h2').inner_text() == 'Experiment settings'
    assert document(page) == original
    card.press('Shift+F10')
    page.keyboard.press('Home')
    page.keyboard.press('Enter')
    assert document(page)['children'][0]['children'][0]['id'] == 'group'
    assert page.locator('.node-card.selected').get_attribute('data-select') == 'evaluate-checkpoint/group'
    page.click('#undo')
    assert document(page) == original
    page.click('#redo')
    assert document(page)['children'][0]['children'][0]['id'] == 'group'


def test_add_from_blank_blocks_and_builder_background(empty_page, tmp_path):
    page = empty_page
    page.click('#new-workflow')
    page.click('#insert')
    page.get_by_role('menuitem', name='Add model').click()
    assert document(page)['id'] == 'new-experiment'
    assert page.locator('.model-block').count() == 1
    assert page.locator('#blocks [data-new-model]').input_value() == ''
    page.select_option('#blocks [data-new-model]', LORA)
    page.click('#undo')
    page.locator('#blocks').click(position={'x': 6, 'y': 6}, button='right')
    page.get_by_role('menuitem', name='Group', exact=True).click()
    assert page.locator('#view-builder').is_visible()
    page.click('#undo')
    assert page.locator('#view-blocks').is_visible()
    page.click('#redo')
    page.locator('#canvas-scroll').click(position={'x': 6, 'y': 6}, button='right')
    page.get_by_role('menuitem', name='Train → evaluate').click()
    plan = export_plan(page, tmp_path)
    assert [step['node'] for step in plan['steps']] == [
        'group/train-evaluate', 'group/train-evaluate/evaluate-checkpoint']


def test_canvas_controls_keep_native_editing_and_drafts_safe(page):
    initial = document(page)
    page.click('#focus-mode')
    assert page.locator('.inspector').is_hidden()
    page.locator('.model-block [data-select]').click()
    assert page.locator('.inspector').is_visible()
    assert page.locator('[data-tasks]').evaluate(
        "e => e.dispatchEvent(new MouseEvent('contextmenu', {bubbles:true, cancelable:true}))")
    page.click('#tab-plan')
    assert page.locator('#inspector h2').inner_text() == 'Model settings'
    page.click('#tab-yaml')
    page.fill('#yaml-source', 'pending: true')
    assert page.locator('#inspector [data-model]').is_disabled()
    page.click('#tab-blocks')
    assert page.locator('.model-block.selected [data-model]').is_disabled()
    assert page.locator('#insert').is_disabled()
    page.locator('.block-handle').first.click(button='right')
    assert page.locator('#insert-menu').is_hidden()
    assert page.locator('#yaml-source').input_value() == 'pending: true'
    assert document(page) == initial


def test_insert_menu_fits_small_screens_and_dismisses_outside(page):
    page.set_viewport_size({'width': 360, 'height': 640})
    page.locator('#block-scroll').scroll_into_view_if_needed()
    assert page.locator('#block-scroll').evaluate('e => e.scrollWidth <= e.clientWidth')
    page.click('#insert')
    menu = page.locator('#insert-menu')
    assert menu.evaluate('e => {const r=e.getBoundingClientRect();return r.left>=0 && r.top>=0 && r.bottom<=innerHeight && r.right<=innerWidth}')
    page.mouse.click(352, 8)
    assert menu.is_hidden()
