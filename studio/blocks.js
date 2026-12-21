/* The editable values are paths into the workflow. Layout never enters that document. */
(function (global) {
  'use strict';
  const C = global.OVLABBuilder;
  const quantization = 'component_patches.policy.settings.runtime.quantization';
  function branch(node, path, entries, catalog) {
    if (!node.config?.evaluate?.profile || node.depends_on?.length) return null;
    const train = node.execute?.includes('train');
    const children = node.children || [];
    const nested = train && children.length === 1 && !node.execute.includes('evaluate');
    if (children.length && !nested) return null;
    const evaluation = nested ? children[0] : node;
    if (!evaluation.execute?.includes('evaluate') ||
        (nested && (evaluation.execute.length !== 1 || evaluation.config || evaluation.children?.length || evaluation.depends_on?.length))) return null;
    const wire = nested ? [path, evaluation.id].filter(Boolean).join('/') : path;
    const entry = entries.find(item => item.path === wire);
    const resolved = C.resolve(entry, 'evaluate', catalog);
    if (!resolved || resolved.unavailable || !resolved.plugin || (resolved.document.components.benchmark && !resolved.components.benchmark) || !resolved.components.protocol) return null;
    const config = node.config.evaluate;
    if (train !== !!node.config.train || (train ? config.checkpoint_from !== path : C.own(config, 'checkpoint_from'))) return null;
    const training = train && C.resolve(entry, 'train', catalog);
    if (train && (!training || training.unavailable)) return null;
    return {path, node, wire, resolved, training, config, slots: catalog.slots?.[resolved.plugin?.provider_ref] || {}};
  }
  function project(root, catalog) {
    const entries = C.flatten(root);
    if (entries.length === 1 && !root.config && !root.execute?.length && !root.depends_on?.length) return [];
    const single = branch(root, '', entries, catalog);
    if (single) return [single];
    if (root.config || root.execute?.length || root.depends_on?.length || !root.children?.length || root.execution?.max_workers !== 1) return null;
    const list = root.children.map(node => branch(node, node.id, entries, catalog));
    const common = model => {
      const {benchmark, metrics, protocol, artifacts} = model.resolved.components;
      // The task and protocol stay shared. Some policies require different camera inputs.
      const scenario = benchmark && C.clone(benchmark);
      if (scenario) delete scenario.settings.observation;
      return {benchmark: scenario, metrics, protocol, artifacts, reporting: model.resolved.document.reporting};
    };
    if (list.some(model => !model || !C.sameDocument(common(model), common(list[0])))) return null;
    return list;
  }
  function compare(root, catalog, modes, index = -1) {
    const models = project(root, catalog);
    if (!models?.length || (modes && (models.length !== 1 || models[0].training))) throw new Error('Choose a single evaluation to expand.');
    if (models[0].path === '') {
      const copy = {id: 'model-1', name: 'Model 1', config: root.config, execute: root.execute};
      if (root.children) copy.children = root.children;
      C.rewriteReferences(copy, '', copy.id);
      delete root.config; delete root.execute;
      root.execution = {max_workers: 1}; root.children = [copy];
    }
    const original = root.children.at(index);
    if (modes) {
      if (modes.length < 2 || new Set(modes).size !== modes.length || modes.some(mode => !models[0].slots.quantization.includes(mode))) throw new Error('Select at least two supported modes.');
      root.children = modes.map((mode, index) => {
        const node = C.clone(original);
        node.id = 'variant-' + (index + 1);
        node.name = 'Quantization · ' + mode;
        C.set(node.config.evaluate, quantization, mode);
        return node;
      });
    } else {
      const copy = C.clone(original);
      let number = root.children.length + 1;
      while (root.children.some(node => node.id === 'model-' + number)) number++;
      copy.id = 'model-' + number;
      copy.name = 'Model ' + number;
      C.rewriteReferences(copy, original.id, copy.id);
      root.children.push(copy);
    }
  }

  function mount({catalog, current, change, esc, toast, select, run, hasDraft}) {
    const $ = sel => document.querySelector(sel);
    const host = $('#blocks'), session = global.OVLABRun.state;
    const observationPath = 'component_patches.benchmark.settings.observation';
    const recipes = catalog.workflows.map(row => row.document).filter(doc => doc.config?.evaluate);
    const starter = recipes.find(doc => project(doc, catalog)?.[0]?.path === '');
    // Labels are presentation only. The registry supplies the policies and all capabilities.
    const labels = {openvla: 'OpenVLA', lora: 'LoRA', openvla_oft: 'OpenVLA-OFT', openvla_quic: 'OpenVLA QuIC', quic: 'QuIC'};
    const readable = name => C.own(labels, name) ? labels[name] : name.replace(/_/g, ' ');
    const precision = mode => mode === 'none' ? 'Unquantized' : mode.replace(/^(\d+)bit$/, '$1-bit');
    const modelOptions = catalog.components.policy.flatMap(row => {
      const plugin = C.pluginForPolicy(catalog, row.document);
      if (!plugin?.deployment?.profile) return [];
      const profiles = catalog.evaluation.filter(item => item.document.deployment?.profile === plugin.deployment.profile);
      const profile = profiles.find(item => item.document.components?.policy === row.ref) || profiles[0];
      if (!profile) return [];
      const slots = catalog.slots?.[plugin.provider_ref] || {};
      const family = readable(plugin.family || row.document.type);
      const label = plugin.family === 'lora' && plugin.project ? readable(plugin.project) + ' · ' + family : family;
      const template = recipes.find(doc => {
        const evaluation = doc.config.evaluate;
        return evaluation.profile === profile.ref &&
          (evaluation.patch?.components?.policy || profile.document.components.policy) === row.ref;
      });
      const checkpoint = template?.config.evaluate.component_patches?.policy?.settings?.checkpoint_id || row.document.settings?.checkpoint_id;
      return [{ref: row.ref, label, profile, plugin, slots, checkpoint, template}];
    });
    // Restoring an inherited value must also restore its source in the resolved plan.
    function componentValue(model, path, value) {
      const [, kind, ...field] = path.split('.');
      const ref = model.resolved.document.components[kind];
      const source = catalog.components[kind].find(row => row.ref === ref);
      const inherited = C.get(source.document, field.join('.'));
      C.set(model.config, path, C.sameDocument(value, inherited) ? undefined : value);
    }
    let models, positions = {}, layoutId;
    const option = (value, label, active) => `<option value="${esc(value)}" ${active === value ? 'selected' : ''}>${esc(label)}</option>`;
    const field = (label, content) => `<label class="block-field">${esc(label)}${content}</label>`;
    const heading = (name, title) => `<div class="block-handle" role="button" tabindex="0" aria-controls="inspector" aria-haspopup="menu"><span>${esc(name)}</span><strong>${esc(title)}</strong></div>`;
    const number = (label, path, value, min = 1) => field(label, `<input type="number" step="1" min="${min}" value="${esc(value)}" data-number="${path}">`);
    function modelSelect(selected) {
      const choices = modelOptions.map(row => option(row.ref, row.label, selected)).join('');
      return selected ? field('Model', `<select data-model>${choices}</select>`) :
        `<label class="block-field model-picker"><svg aria-hidden="true"><use href="#i-plus"/></svg>
          <select aria-label="Choose model" data-model data-new-model><option value="" selected disabled>Choose model</option>${choices}</select></label>`;
    }
    function modelCatalog() {
      return `<div class="model-catalog">${modelOptions.map(row => {
        const modes = (row.slots.quantization || []).map(precision);
        const methods = (row.slots.adapters || []).map(readable);
        const tags = [...methods.map(m => m + ' adapter'), ...modes];
        if (row.plugin.capabilities?.observation?.proprioception?.required) tags.push('Needs proprioception');
        return `<button class="catalog-model" data-choose-model="${esc(row.ref)}">
          <strong>${esc(row.label)}<svg aria-hidden="true"><use href="#i-chevron"/></svg></strong>
          <small>${esc(row.checkpoint || row.ref)}</small>
          <span>${tags.map(tag => `<span>${esc(tag)}</span>`).join('')}</span></button>`;
      }).join('')}</div>`;
    }
    function pickerCard() {
      return `<article class="block model-block" data-block="picker">
        ${heading('Model ' + (models.length + 1), models.length ? 'Compare models' : 'New model')}
        ${modelSelect()}
        <p>Adapter and precision options appear after selection.</p>
        <div class="block-actions"><button class="text-button" data-select="">Settings</button>
        ${models.length ? '<button class="text-button" data-clear-selection>Cancel</button>' : ''}</div></article>`;
    }
    function slot(content, optional = false) {
      return `<div class="model-slot${optional ? ' optional' : ''}">${content}</div>`;
    }
    function modelFields(model) {
      const {resolved, slots, training, config} = model;
      const settings = resolved.components.policy.settings;
      let base = modelSelect(resolved.document.components.policy);
      if (settings.checkpoint_id && !config.checkpoint) base += field('Base checkpoint', `<input data-base ${training ? 'readonly' : ''} value="${esc(training?.document?.model.base_checkpoint || settings.checkpoint_id)}">`);
      let content = slot(base);
      if (slots.adapters?.length) {
        const active = training ? 'train' : config.checkpoint || 'profile';
        const checkpoints = new Map(session.checkpoints.filter(row => slots.adapters.includes(row.method))
          .map(row => [row.checkpoint_id, [row.base, row.checkpoint_id].filter(Boolean).join(' · ')]));
        if (config.checkpoint && !checkpoints.has(config.checkpoint)) checkpoints.set(config.checkpoint, config.checkpoint);
        const required = resolved.plugin.capabilities?.checkpoint_binding?.adapter_identity;
        const train = training || trainingConfig(resolved);
        const bundled = resolved.plugin.capabilities?.checkpoints?.artifact_forms?.includes('merged_full_weights');
        const choices = [
          !required || active === 'profile' ? option('profile', bundled ? 'Use merged weights' : 'From policy', active) : '',
          train ? option('train', 'Train new · ' + readable(C.trainingMethod(train.document.training)), active) : '',
          ...[...checkpoints].map(([id, label]) => option(id, label, active))
        ].filter(Boolean);
        let adapterFields = field('Adapter', `<select data-adapter>${choices.join('')}</select>`);
        if (config.checkpoint) adapterFields += `<p>${esc(config.checkpoint)}</p>`;
        if (training) {
          adapterFields += `<p>Training data · ${esc(training.document.dataset.ref)}</p>`;
          adapterFields += number('Optimizer steps', 'train', training.document.training.max_steps);
          if (slots.gpu_counts?.length) adapterFields += field('Training GPUs', `<select data-training-gpus>${slots.gpu_counts.map(n => option(n, n, training.document.resources?.gpu_count)).join('')}</select>`);
        }
        content += slot(adapterFields, active === 'profile');
      }
      const modes = slots.quantization || [], mode = settings.runtime?.quantization;
      if (modes.length === 1 && modes[0] === mode) {
        content += '<p class="fixed-precision">Inference · ' + esc(precision(mode)) + ' only</p>';
      } else if (modes.length) {
        content += slot(field('Inference quantization', `<select data-quant>${modes.map(m => option(m, precision(m), mode)).join('')}</select>`), mode === 'none');
      }
      return content;
    }
    function modelCard(model, index) {
      const {wire, training, slots} = model, modes = slots.quantization || [];
      let content = modelFields(model);
      if (modes.length > 1 && !training && models.length === 1) {
        content += `<details class="sweep"><summary>Compare precision</summary>${modes.map(mode => `<label><input type="checkbox" checked value="${esc(mode)}"> ${esc(precision(mode))}</label>`).join('')}<button class="text-button" data-sweep>Create variants</button></details>`;
      }
      const result = session.compatibility[wire], issue = failure(model);
      const phase = training ? 'Train → evaluate' : 'Evaluate';
      const title = model.path && model.node.name && !/^Model \d+$/.test(model.node.name) ? model.node.name : phase;
      const message = issue || (result ? (result.status === 'template' ? 'Template checked' : 'Compatible') + ' · ' + result.episodes + (result.episodes === 1 ? ' episode' : ' episodes') :
        session.online ? 'Check with Run' : 'Validate with the CLI');
      return `<article class="block model-block" data-block="model-${index}" data-index="${index}">
        ${heading('Model ' + (index + 1), title)}
        ${content}<div class="wire-label ${issue ? 'bad' : result ? 'good' : ''}">${esc(message)}</div>
        <div class="block-actions"><button class="text-button" data-select="${esc(model.path)}">Settings</button>
        ${models.length > 1 ? '<button class="text-button" data-remove-model>Remove</button>' : ''}</div></article>`;
    }
    const benchmarkOptions = catalog.components.benchmark
      .filter(row => row.document.type === 'mock' || C.pluginForBenchmark(catalog, row.document))
      .sort((a, b) => Number(a.document.type === 'mock') - Number(b.document.type === 'mock'));
    const benchmarkLabel = row => row.document.type === 'libero' ? 'LIBERO' : row.document.type === 'mock' ? 'Mock · test only' : readable(row.document.type);
    const suiteLabel = suite => String(suite).replace(/^libero_/, 'LIBERO ').replace(/_/g, ' ').replace(/\b[a-z]/g, c => c.toUpperCase());
    const benchmarkRef = config => config.patch?.components?.benchmark ?? C.profile(catalog, 'evaluate', config.profile)?.document.components.benchmark;
    function observationOptions(ref) {
      return recipes.filter(doc => benchmarkRef(doc.config.evaluate) === ref)
        .map(doc => C.get(doc.config.evaluate, observationPath)).filter(row => row?.profile);
    }
    function benchmarkPicker() {
      const choices = benchmarkOptions.map(row => option(row.ref, benchmarkLabel(row))).join('');
      return `<label class="block-field model-picker benchmark-picker"><svg aria-hidden="true"><use href="#i-plus"/></svg>
        <select aria-label="Choose benchmark" data-component-ref="benchmark" data-new-benchmark><option value="" selected disabled>Choose benchmark</option>${choices}</select></label>
        <p>Choose the environment and tasks for ${models.length === 1 ? 'this model' : 'all ' + models.length + ' models'}.</p>`;
    }
    function sharedSuites(suites) {
      return Object.keys(suites).filter(key => models.every(model => {
        const required = C.requiredSuite(model.resolved.plugin, suites);
        return !required || required === key;
      }));
    }
    function benchmarkCatalog() {
      const providers = benchmarkOptions.filter(row => row.document.type !== 'mock');
      return `<div class="model-catalog">${providers.map(row => {
        const {settings, provider} = row.document;
        const suites = catalog.benchmark_tasks?.[provider];
        const keys = suites ? sharedSuites(suites) : [];
        const description = suites ? keys.length + (keys.length === 1 ? ' suite · ' : ' suites · ') + keys.reduce((n, key) => n + Object.keys(suites[key]).length, 0) + ' tasks' :
          settings.task_ids !== undefined ? 'Select tasks by ID' : row.label;
        const options = suites ? keys.map(key =>
          `<button data-choose-benchmark="${esc(row.ref)}" data-choose-suite="${esc(key)}">${esc(suiteLabel(key))}</button>`).join('') : '';
        return `<section class="benchmark-option">
          <button class="catalog-model" data-choose-benchmark="${esc(row.ref)}">
            <strong>${esc(benchmarkLabel(row))}<svg aria-hidden="true"><use href="#i-chevron"/></svg></strong>
            <small>${esc(description)}</small>
          </button>${options ? `<div class="suite-options">${options}</div>` : ''}</section>`;
      }).join('')}</div>`;
    }
    function taskChooser(tasks, indices) {
      const entries = Object.entries(tasks), all = indices === 'all';
      const selected = new Set(all ? entries.map(([id]) => Number(id)) : Array.isArray(indices) ? indices : []);
      return `<details class="task-chooser" data-keep-open>
        <summary>Choose by name <span>${selected.size} / ${entries.length}</span></summary>
        <div class="task-actions"><button class="text-button" data-choose-tasks="all">Select all</button>
        <button class="text-button" data-choose-tasks="${esc(entries[0][0])}">First only</button></div>
        <div class="benchmark-task-list">${entries.map(([id, name]) =>
          `<label title="${esc(name)}"><input type="checkbox" data-benchmark-task="${esc(id)}" ${selected.has(Number(id)) ? 'checked' : ''}>
          <span>${esc(id)}</span>${esc(name.replace(/_/g, ' '))}</label>`).join('')}</div></details>`;
    }
    function benchmarkFields(model) {
      const {components, document: doc, benchmarkPlugin} = model.resolved;
      const benchmark = components.benchmark, protocol = components.protocol.execution;
      if (!benchmark) return benchmarkPicker();
      const {settings} = benchmark, ref = doc.components.benchmark;
      const choices = (kind, label) => {
        const items = kind === 'benchmark' ? benchmarkOptions : catalog.components[kind];
        return field(label, `<select data-component-ref="${kind}">${items.map(row => option(row.ref, kind === 'benchmark' ? benchmarkLabel(row) : row.document.type || row.label, doc.components[kind])).join('')}</select>`);
      };
      const suites = catalog.benchmark_tasks?.[benchmark.provider], tasks = C.benchmarkTasks(catalog, benchmark);
      let identity = choices('benchmark', 'Benchmark');
      if (settings.suite && suites) {
        const keys = sharedSuites(suites);
        const invalid = keys.includes(settings.suite) ? '' : `<option value="" selected disabled>${esc(suiteLabel(settings.suite))} · incompatible</option>`;
        identity += field('Task suite', `<select data-suite>${invalid}${keys.map(key => option(key, suiteLabel(key), settings.suite)).join('')}</select>`);
        if (keys.length === 1) identity += `<p>Selected policy requires ${esc(suiteLabel(keys[0]))}.</p>`;
      }
      if (benchmark.type === 'mock') identity += '<p>Synthetic test environment. Check policy compatibility before running.</p>';
      let content = slot(identity);
      if (benchmarkPlugin?.authoring?.task_selection?.format === 'indices') {
        const indices = settings.task_indices;
        content += slot(field('Task indices', `<input data-tasks value="${esc(indices)}" placeholder="0,1 or all">`) +
          (tasks && Object.keys(tasks).length ? taskChooser(tasks, indices) : ''));
      }
      if (settings.task_ids !== undefined) content += slot(field('Task IDs', `<input data-task-ids value="${esc(settings.task_ids)}" placeholder="Comma-separated IDs or all">`));
      const observations = observationOptions(ref);
      const inputs = models.map(row => row.resolved.components.benchmark.settings.observation);
      if (inputs.some(input => !C.sameDocument(input, inputs[0]))) {
        const profiles = inputs.map((input, i) => {
          const label = input?.profile ? readable(input.profile) : 'Custom';
          const cameras = Object.keys(input?.cameras || {}).length;
          return `<p>Model ${i + 1} · ${esc(label)}${cameras ? ' · ' + cameras + (cameras === 1 ? ' camera' : ' cameras') : ''}</p>`;
        });
        content += slot('<strong class="observation-title">Observation by model</strong>' + profiles.join(''));
      } else if (benchmarkPlugin && observations.length && settings.observation) {
        const selected = C.get(model.config, observationPath);
        const active = selected ? observations.findIndex(row => C.sameDocument(row, selected)) : -2;
        const base = catalog.components.benchmark.find(row => row.ref === ref).document.settings.observation?.profile;
        content += slot(field('Observation', `<select data-observation>${option(-2, base ? readable(base).replace(/rgb/i, 'RGB') + ' · default' : 'Benchmark default', active)}
          ${active === -1 ? '<option value="-1" selected disabled>Custom</option>' : ''}
          ${observations.map((row, i) => option(i, readable(row.profile).replace(/oft/i, 'OFT'), active)).join('')}</select>`), active === -2);
      }
      const selected = settings.task_indices ?? settings.task_ids;
      const count = Array.isArray(selected) ? selected.length : tasks ? Object.keys(tasks).length : settings.task_count;
      const episodes = count * protocol.rollouts_per_task;
      content += slot(`<div class="field-row">${number('Rollouts', 'rollouts_per_task', protocol.rollouts_per_task)}${number('Seed', 'base_seed', protocol.base_seed, 0)}</div>` +
        number('Step limit', 'maximum_episode_steps', protocol.maximum_episode_steps) +
        (episodes > 0 ? `<p class="episode-count">${episodes} episode${episodes === 1 ? '' : 's'}${models.length > 1 ? ' per model · ' + episodes * models.length + ' total' : ''}</p>` : ''));
      const renderers = Object.keys(benchmarkPlugin?.execution_profiles || {});
      let advanced = doc.deployment && renderers.length ? field('Renderer', `<select data-renderer>${option('', 'Provider default', doc.deployment.renderer ?? '')}
        ${renderers.map(key => option(key, key, doc.deployment.renderer)).join('')}</select>`) : '';
      advanced += choices('metrics', 'Metrics');
      advanced += field('Evaluation report', `<select data-report>${catalog.reports.map(r => option(r.ref, r.label, doc.reporting?.config)).join('')}</select>`);
      return content + `<details class="benchmark-advanced" data-keep-open><summary>Execution &amp; reporting</summary>${slot(advanced)}</details>`;
    }
    function benchmarkCard(model) {
      const benchmark = model.resolved.components.benchmark;
      const title = benchmark ? (benchmark.settings.suite ? suiteLabel(benchmark.settings.suite) : readable(benchmark.type)) : 'New benchmark';
      return `<article class="block benchmark-block" data-block="benchmark">${heading(models.length > 1 ? 'Shared benchmark' : 'Benchmark', title)}${benchmarkFields(model)}
        ${benchmark ? '' : benchmarkCatalog()}
        <button class="text-button" data-select="${esc(model.wire)}">Settings</button></article>`;
    }
    function targetFields(row) {
      const content = session.online ? field('Placement', `<select data-target>${run.options()}</select>`) :
        '<p>Open <code>ovlab editor --serve</code> to select a local target.</p>';
      return `${content}${row ? `<p>${Object.entries(row.roles).map(([role, engine]) => esc(role) + ' · ' + esc(engine)).join('<br>')}</p>
        ${row.gpus.length ? `<p>GPU ${esc(row.gpus.join(', '))}</p>` : ''}
        ${row.vram ? `<p>≥ ${esc(row.vram.require_free_gib)} GiB free before launch. This check does not cap memory use.</p>` : ''}` : ''}`;
    }
    function targetCard() {
      const row = session.targets.find(row => row.id === session.target);
      return `<article class="block target-block" data-block="target">${heading('Run target', row?.id || (session.online ? 'Local' : 'Offline'))}
        ${targetFields(row)}
        <div class="block-actions"><button class="text-button" data-select="">Settings</button>
        ${session.online ? '<button class="button small primary" data-review>Review run</button>' : ''}</div></article>`;
    }
    function properties(kind, path) {
      if (kind === 'picker') return {title: 'Choose model', subtitle: 'Model ' + (models.length + 1), fields: models.length ? modelCatalog() : modelSelect()};
      if (kind === 'model') {
        const index = models.findIndex(item => item.path === path), model = models[index];
        return {title: 'Model settings', subtitle: 'Model ' + (index + 1) + ' · ' + (model.node.name || model.node.id), index, fields: modelFields(model)};
      }
      if (kind === 'benchmark') {
        const benchmark = models[0].resolved.components.benchmark;
        if (!benchmark) return {title: 'Choose benchmark', subtitle: 'Shared evaluation settings', fields: benchmarkPicker() + benchmarkCatalog()};
        const scope = models.length > 1 ? ' · Shared by ' + models.length + ' models' : '';
        return {title: 'Benchmark settings', subtitle: (benchmark.settings.suite ? suiteLabel(benchmark.settings.suite) : readable(benchmark.type)) + scope, fields: benchmarkFields(models[0])};
      }
      const row = session.targets.find(row => row.id === session.target);
      return {title: 'Run target settings', subtitle: row?.id || (session.online ? 'Local' : 'Offline'), fields: targetFields(row)};
    }
    function highlight(kind, path) {
      // Unconfigured comparison cards are temporary UI, never workflow nodes.
      if (models.length) {
        const picker = host.querySelector('[data-block="picker"]');
        if (kind === 'picker' && !picker) host.querySelector('.models').insertAdjacentHTML('beforeend', pickerCard());
        if (kind !== 'picker' && picker) picker.remove();
      }
      for (const card of host.querySelectorAll('[data-block]')) {
        const active = kind === 'model' ? models[card.dataset.index]?.path === path : card.dataset.block === kind;
        card.classList.toggle('selected', active);
        card.querySelector('.block-handle').setAttribute('aria-pressed', String(active));
      }
    }
    function failure(model) {
      return [model.path, model.wire].includes(session.failure?.node) ? session.failure.message : null;
    }
    function wires() {
      const svg = host.querySelector(':scope > svg');
      if (!svg || !host.offsetWidth || !svg.getClientRects().length) return;
      const link = (a, b, status) => {
        const x = a.offsetLeft + a.offsetWidth, y = a.offsetTop + 51, tx = b.offsetLeft, ty = b.offsetTop + 51;
        const mx = (x + tx) / 2;
        return `<g class="${status}"><path d="M${x} ${y} C${mx} ${y} ${mx} ${ty} ${tx} ${ty}"/><circle cx="${x}" cy="${y}" r="3"/><path d="M${tx - 5} ${ty - 4}l5 4-5 4"/></g>`;
      };
      const bench = host.querySelector('.benchmark-block');
      svg.setAttribute('width', host.scrollWidth);
      svg.setAttribute('height', host.scrollHeight);
      svg.innerHTML = [...host.querySelectorAll('.model-block[data-index]')].map((node, i) => link(node, bench,
        failure(models[i]) ? 'bad' : session.compatibility[models[i].wire] ? 'good' : '')).join('') +
        link(bench, host.querySelector('.target-block'), '');
    }
    function syncDraft() {
      $('#compare').disabled = hasDraft() || !models?.length;
      for (const element of document.querySelectorAll('[data-benchmark-task], [data-choose-tasks], [data-choose-benchmark], [data-choose-model], .block-field input, .block-field select, .sweep input, [data-sweep], [data-remove-model]')) {
        element.disabled = hasDraft() || (element.matches('[data-adapter], [data-suite]') && element.options.length === 1);
      }
    }
    function render(list, visible) {
      // The inspector remains editable alongside the plan and YAML.
      models = list;
      if (!visible) return;
      if (layoutId !== current().id) { positions = {}; layoutId = current().id; }
      $('#compare').hidden = !list.length;
      $('#block-message').textContent = list.length > 1 ? 'Sequential · grouped report' : 'Right-click to add';
      if (!list.length) {
        $('#reset-layout').disabled = true;
        const empty = starter && modelOptions.length ?
          `<div class="models">${pickerCard()}</div><section class="model-library"><h2>Available models</h2>${modelCatalog()}</section>` :
          '<div class="empty-state">Choose a repository workflow or add a node in Builder.</div>';
        global.OVLABStudioDOM.render(host, empty);
        return;
      }
      global.OVLABStudioDOM.render(host, `<div class="models">${list.map(modelCard).join('')}</div>${benchmarkCard(list[0])}${targetCard()}<svg aria-hidden="true"></svg>`);
      positionCards();
    }
    function positionCards() {
      $('#reset-layout').disabled = !Object.keys(positions).length || !models.length;
      for (const card of host.querySelectorAll('[data-block]')) {
        const [x, y] = positions[card.dataset.block] || [0, 0];
        card.style.left = x + 'px'; card.style.top = y + 'px';
      }
      requestAnimationFrame(wires);
    }
    function trainingConfig(evaluated) {
      const methods = catalog.slots?.[evaluated.plugin?.provider_ref]?.adapters || [];
      const suite = evaluated.components.benchmark?.settings.suite;
      const defaultSuite = starter && catalog.components.benchmark.find(row => row.ref === benchmarkRef(starter.config.evaluate))?.document.settings.suite;
      const examples = catalog.workflows.map(row => row.document.config?.train).filter(Boolean);
      const dataset = examples.map(train => train.patch?.dataset).find(row => row?.ref && row.ref.split('/').at(-1) === (suite || defaultSuite));
      const profiles = catalog.training.map(row => row.document.dataset.ref || !dataset ?
        {profile: row.ref} : {profile: row.ref, patch: {dataset}});
      for (const train of [...examples, ...profiles]) {
        const resolved = C.resolve({state: {train}}, 'train', catalog);
        if (!C.bindingCompatible(resolved, evaluated)) continue;
        if (!methods.includes(C.trainingMethod(resolved.document.training))) continue;
        if (resolved.document.dataset.ref) return resolved;
      }
    }
    function adapter(model, value) {
      const {node, config} = model;
      delete config.checkpoint;
      delete config.checkpoint_from;
      if (value === 'train') {
        const evaluated = C.resolve({state: {evaluate: config}}, 'evaluate', catalog);
        const train = trainingConfig(evaluated);
        if (!train) throw new Error('No matching training profile and dataset are registered.');
        node.config.train = C.clone(train.state);
        node.execute = ['train'];
        node.children = [{id: 'evaluate-checkpoint', execute: ['evaluate']}];
        config.checkpoint_from = model.path;
      } else {
        delete node.config.train; delete node.children; node.execute = ['evaluate'];
        if (value !== 'profile') config.checkpoint = value;
      }
    }
    function configureModel(model, value) {
      const {plugin, profile, template} = modelOptions.find(row => row.ref === value);
      const priorBenchmark = benchmarkRef(model.config);
      adapter(model, 'profile');
      model.config.profile = profile.ref;
      // Preserve the choice even when switching to a profile with its own benchmark.
      C.set(model.config, 'patch.components.benchmark', priorBenchmark || (profile.document.components.benchmark ? '' : undefined));
      C.set(model.config, 'patch.components.policy', value === profile.document.components.policy ? undefined : value);
      C.set(model.config, 'component_patches.policy', undefined);
      C.set(model.config, 'patch.deployment.profile', undefined);
      const recipe = template?.config.evaluate;
      // Preserve custom names and metadata when switching a model.
      if (recipe) {
        if (model.node === current() && recipes.some(doc => doc.id === model.node.id && doc.name === model.node.name)) {
          model.node.id = template.id;
          model.node.name = template.name;
        }
        const experiment = model.config.patch?.experiment;
        if (experiment && recipe.patch?.experiment &&
            recipes.some(doc => C.sameDocument(experiment, doc.config.evaluate.patch?.experiment))) {
          C.set(model.config, 'patch.experiment', C.clone(recipe.patch.experiment));
        }
      }
      if (recipe?.component_patches?.policy) C.set(model.config, 'component_patches.policy', C.clone(recipe.component_patches.policy));
      const prior = C.get(model.config, observationPath);
      const ref = benchmarkRef(model.config);
      if (ref && (!prior || observationOptions(ref).some(row => C.sameDocument(row, prior)))) {
        const observation = recipe && benchmarkRef(recipe) === ref ? C.get(recipe, observationPath) : undefined;
        C.set(model.config, observationPath, observation && C.clone(observation));
      }
      if (plugin.capabilities?.checkpoint_binding?.adapter_identity) adapter(model, 'train');
    }
    function chooseBenchmark(ref, suite) {
      if (models[0].resolved.document.components.benchmark === ref && !suite) return;
      const templates = models.map(model => {
        const option = modelOptions.find(row => row.ref === model.resolved.document.components.policy);
        const config = option?.template?.config.evaluate;
        return config && benchmarkRef(config) === ref ? config : null;
      });
      const template = templates.find(Boolean) || (starter && benchmarkRef(starter.config.evaluate) === ref ? starter.config.evaluate : null);
      const patch = template?.component_patches?.benchmark;
      const benchmark = benchmarkOptions.find(row => row.ref === ref).document;
      if (!change(() => {
        for (const [index, model] of models.entries()) {
          C.set(model.config, 'patch.components.benchmark', ref);
          C.set(model.config, 'component_patches.benchmark', patch && C.clone(patch));
          const observation = C.get(templates[index], observationPath);
          C.set(model.config, observationPath, observation && C.clone(observation));
          if (suite && suite !== benchmark.settings.suite) {
            C.set(model.config, 'component_patches.benchmark.settings.suite', suite);
            const first = Object.keys(catalog.benchmark_tasks[benchmark.provider][suite])[0];
            C.set(model.config, 'component_patches.benchmark.settings.task_indices', [Number(first)]);
          }
          C.set(model.config, 'patch.deployment.renderer', undefined);
        }
      })) return;
      if (models?.length) select(models[0].wire, 'benchmark');
    }
    function editBenchmark() {
      select(models[0].wire, 'benchmark');
      const picker = host.querySelector('[data-component-ref="benchmark"]');
      picker.scrollIntoView({block: 'center', inline: 'nearest'});
      picker.focus({preventScroll: true});
    }
    function chooseTasks(indices) {
      change(() => {
        if (!indices.length) throw new Error('Keep at least one task selected.');
        for (const row of models) componentValue(row, 'component_patches.benchmark.settings.task_indices', C.clone(indices));
      });
    }
    $('.workspace').addEventListener('change', event => {
      if (!event.target.closest('#blocks, .block-properties')) return;
      const input = event.target, value = input.value.trim(), data = input.dataset;
      if (input.matches('[data-benchmark-task]')) {
        const {benchmark} = models[0].resolved.components;
        const ids = benchmark.settings.task_indices;
        const selected = new Set(ids === 'all' ? Object.keys(C.benchmarkTasks(catalog, benchmark)).map(Number) : Array.isArray(ids) ? ids : []);
        if (input.checked) selected.add(Number(data.benchmarkTask));
        else selected.delete(Number(data.benchmarkTask));
        chooseTasks([...selected]);
        return;
      }
      if (input.type === 'checkbox') return;
      if (data.componentRef === 'benchmark') { chooseBenchmark(value); return; }
      if (input.matches('[data-new-model]')) { addModel(value); return; }
      if (input.matches('[data-target]')) { run.selectTarget(value); return; }
      const model = models[input.closest('[data-index]')?.dataset.index || 0];
      if (input.matches('[data-model]') && host.contains(input)) select(model.path, 'model');
      change(() => {
        if (input.matches('[data-model]')) configureModel(model, value);
        else if (input.matches('[data-adapter]')) adapter(model, value);
        else if (input.matches('[data-quant]')) componentValue(model, quantization, value);
        else if (input.matches('[data-base]')) {
          componentValue(model, 'component_patches.policy.settings.checkpoint_id', value);
          if (model.resolved.components.policy.settings.processor_id !== undefined) componentValue(model, 'component_patches.policy.settings.processor_id', value);
        } else if (input.matches('[data-training-gpus]')) C.set(model.node.config.train, 'patch.resources.gpu_count', Number(value));
        else if (data.number === 'train') C.set(model.node.config.train, 'patch.training.max_steps', Number(value));
        else for (const row of models) {
          if (data.componentRef) {
            C.set(row.config, 'patch.components.' + data.componentRef, value);
            C.set(row.config, 'component_patches.' + data.componentRef, undefined);
          } else if (input.matches('[data-suite]')) {
            const benchmark = row.resolved.components.benchmark;
            if (value === benchmark.settings.suite) continue;
            const tasks = catalog.benchmark_tasks[benchmark.provider][value];
            componentValue(row, 'component_patches.benchmark.settings.suite', value);
            const indices = benchmark.settings.task_indices === 'all' ? 'all' : [Number(Object.keys(tasks)[0])];
            componentValue(row, 'component_patches.benchmark.settings.task_indices', indices);
          } else if (input.matches('[data-observation]')) {
            const observations = observationOptions(row.resolved.document.components.benchmark);
            C.set(row.config, observationPath, value === '-2' ? undefined : C.clone(observations[Number(value)]));
          } else if (input.matches('[data-renderer]')) C.set(row.config, 'patch.deployment.renderer', value || undefined);
          else if (data.number) componentValue(row, 'component_patches.protocol.execution.' + data.number, Number(value));
          else if (input.matches('[data-report]')) C.set(row.config, 'patch.reporting.config', value);
          else if (input.matches('[data-tasks],[data-task-ids]')) {
            const ids = input.matches('[data-task-ids]');
            const parts = value.split(',').map(s => s.trim());
            if (value !== 'all' && parts.some(v => !v || (!ids && !/^\d+$/.test(v)))) throw new Error('Enter comma-separated tasks or all.');
            componentValue(row, 'component_patches.benchmark.settings.' + (ids ? 'task_ids' : 'task_indices'), value === 'all' ? value : ids ? parts : parts.map(Number));
          }
        }
      });
    });
    $('.workspace').addEventListener('click', event => {
      const benchmark = event.target.closest('[data-choose-benchmark]');
      if (benchmark) { chooseBenchmark(benchmark.dataset.chooseBenchmark, benchmark.dataset.chooseSuite); return; }
      const tasks = event.target.closest('[data-choose-tasks]');
      if (tasks) {
        const value = tasks.dataset.chooseTasks;
        chooseTasks(value === 'all' ? 'all' : [Number(value)]);
        return;
      }
      const choice = event.target.closest('[data-choose-model]');
      if (choice) addModel(choice.dataset.chooseModel);
    });
    host.addEventListener('click', event => {
      const button = event.target.closest('button');
      if (!button) return;
      if (button.hasAttribute('data-review')) $('#run').click();
      if (button.hasAttribute('data-remove-model')) change(() => current().children.splice(Number(button.closest('[data-index]').dataset.index), 1));
      if (button.hasAttribute('data-sweep')) {
        const modes = [...host.querySelectorAll('.sweep input:checked')].map(input => input.value);
        change(() => compare(current(), catalog, modes));
      }
    });
    function startModel() {
      select('', 'picker');
      const picker = host.querySelector('[data-new-model]');
      picker.closest('.block').scrollIntoView({block: 'nearest', inline: 'nearest'});
      picker.focus({preventScroll: true});
    }
    function addModel(value, index = -1) {
      const root = current();
      let node;
      if (!change(() => {
        if (models.length) {
          compare(root, catalog, undefined, index);
          node = root.children.at(-1);
        } else {
          node = root;
          node.config = C.clone(starter.config);
          C.set(node.config.evaluate, 'patch.components.benchmark', '');
          C.set(node.config.evaluate, 'component_patches.benchmark', undefined);
        }
        if (value) configureModel({node, path: node === root ? '' : node.id, config: node.config.evaluate}, value);
      })) return;
      if (!models?.length) return;
      select(node === root ? '' : node.id, 'model');
      const card = host.querySelector('.model-block.selected');
      card.scrollIntoView({block: 'nearest', inline: 'nearest'});
      card.querySelector('[data-model]').focus({preventScroll: true});
    }
    $('#compare').onclick = startModel;
    $('#reset-layout').onclick = () => {
      positions = {};
      positionCards();
      $('#block-scroll').scrollTo(0, 0);
    };
    let drag;
    host.addEventListener('pointerdown', event => {
      const card = event.target.closest('.block-handle')?.parentElement;
      if (!card || card.dataset.block === 'picker' || event.button || getComputedStyle(card).position !== 'relative') return;
      drag = {card, x: event.clientX - parseFloat(card.style.left), y: event.clientY - parseFloat(card.style.top)};
      card.setPointerCapture(event.pointerId);
    });
    host.addEventListener('pointermove', event => {
      if (!drag) return;
      const {card, x, y} = drag, dx = Math.round(event.clientX - x), dy = Math.round(event.clientY - y);
      if (card.offsetLeft + dx - parseFloat(card.style.left) < 0 || card.offsetTop + dy - parseFloat(card.style.top) < 0) return;
      card.style.left = dx + 'px'; card.style.top = dy + 'px';
      positions[card.dataset.block] = [dx, dy]; $('#reset-layout').disabled = false; wires();
    });
    host.addEventListener('lostpointercapture', () => { drag = null; });
    host.addEventListener('toggle', wires, true);
    new ResizeObserver(wires).observe(host);
    $('#save-layout').onclick = () => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([JSON.stringify({id: layoutId, positions})], {type: 'application/json'}));
      a.download = layoutId + '.studio.json'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 500);
    };
    $('#load-layout').onclick = () => $('#layout-file').click();
    $('#layout-file').onchange = async event => {
      try {
        const file = event.target.files[0];
        if (!file || file.size > 65536) throw new Error('Choose a small Studio layout.');
        const layout = C.guard(JSON.parse(await file.text()));
        if (layout.id !== layoutId || !C.object(layout.positions) || Object.entries(layout.positions).some(([key, p]) =>
          !/^(model-\d+|benchmark|target)$/.test(key) || !Array.isArray(p) || p.length !== 2 || p.some(n => !Number.isInteger(n) || Math.abs(n) > 5000))) throw new Error('Invalid layout for this workflow.');
        positions = layout.positions; positionCards();
      } catch (exc) { toast(exc.message); }
      event.target.value = '';
    };
    return {render, startModel, editBenchmark, duplicateModel: index => addModel(null, index), canStart: starter && modelOptions.length, properties, highlight, syncDraft};
  }
  global.OVLABBlocks = {project, compare, mount};
})(typeof window === 'undefined' ? globalThis : window);
