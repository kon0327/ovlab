/* Session credentials live only in this tab. The supervisor owns all execution state. */
(function (global) {
  'use strict';
  // Only the CLI serves Studio at the origin root. A static copy under a
  // project path must stay offline even when previewed on a loopback server.
  const online = location.protocol === 'http:' && location.hostname === '127.0.0.1' &&
    ['/', '/index.html'].includes(location.pathname);
  const $ = selector => document.querySelector(selector);
  let token, stream, selectedJob, confirmed, busy = false;
  const state = {online, targets: [], checkpoints: [], target: '', compatibility: {}, failure: null};
  async function request(path, data, signal) {
    const headers = {Authorization: 'Bearer ' + token};
    if (data) headers['Content-Type'] = 'application/json';
    const response = await fetch('/api/' + path, {headers, method: data ? 'POST' : 'GET',
      body: data ? JSON.stringify(data) : undefined, signal, cache: 'no-store', redirect: 'error'});
    if (signal && response.ok) return response;
    const value = await response.json();
    if (!response.ok) throw Object.assign(new Error(value.error || 'Studio request failed'), {node: value.node});
    return value;
  }

  async function open() {
    if (!online) return global.OVLAB_BUILDER_CATALOG;
    token = location.hash.slice(1);
    try {
      if (token) sessionStorage.setItem('ovlab.session', token);
      else token = sessionStorage.getItem('ovlab.session');
    } catch (_) { /* A fresh launch still works without browser storage. */ }
    history.replaceState(null, '', location.pathname);
    const catalog = await request('catalog');
    [state.targets, state.checkpoints] = await Promise.all([request('targets'), request('checkpoints')]);
    global.OVLAB_BUILDER_CATALOG = catalog;
    return catalog;
  }
  function mount({esc, current, render, hasDraft, confirmAction}) {
    const dialog = $('#run-dialog'), error = $('#run-error'), plan = $('#run-plan'), start = $('#start-run');
    const jobs = $('#jobs'), target = $('#run-target'), progress = $('#run-progress');
    const active = row => ['queued', 'running', 'cancelling'].includes(row.status);
    function options() {
      return '<option value="">Workflow defaults</option>' + state.targets.map(row =>
        `<option ${row.id === state.target ? 'selected' : ''} ${row.error ? 'disabled' : ''} value="${esc(row.id)}">${esc(row.id)} · ${esc(row.error || row.backend)}</option>`).join('');
    }
    const payload = () => ({workflow: current(), target: state.target || null});
    let last = '';
    function sync() {
      const now = JSON.stringify(payload());
      if (now !== last) {
        last = now;
        confirmed = null;
        state.compatibility = {};
        state.failure = null;
        error.textContent = '';
        plan.replaceChildren();
      }
      const invalid = $('#export').disabled || hasDraft();
      $('#check-run').disabled = invalid || busy;
      start.disabled = !confirmed || invalid || busy;
      target.disabled = busy;
      target.innerHTML = options();
      $('#run-note').textContent = invalid ? 'Resolve errors and apply drafts before planning.' :
        'Review the resolved plan before starting. Closing Studio leaves the job running.';
    }
    function selectTarget(value) {
      state.target = value;
      sync(); render();
    }
    async function perform(action) {
      if (busy) return;
      busy = true;
      error.textContent = '';
      dialog.setAttribute('aria-busy', 'true');
      sync();
      try { await action(); }
      catch (exc) {
        error.textContent = exc.message;
        if (typeof exc.node === 'string') {
          state.failure = {node: exc.node, message: exc.message};
          render();
        }
      } finally {
        busy = false;
        dialog.setAttribute('aria-busy', 'false');
        sync();
      }
    }
    async function inspect() {
      const key = last;
      confirmed = null;
      state.failure = null;
      state.compatibility = {};
      render();
      plan.textContent = 'Resolving profiles and checking compatibility…';
      try {
        const result = await request('plan', payload());
        if (key !== last) return;
        confirmed = result.confirmation;
        state.compatibility = result.compatibility;
        plan.innerHTML = `<strong>${esc(result.id)} · ${result.execution.max_workers} phase worker(s)</strong>
          <ol>${result.steps.map(step => {
            const info = step.phase === 'evaluate' && result.compatibility[step.node];
            const count = info && info.episodes + (info.episodes === 1 ? ' episode' : ' episodes');
            return `<li>${esc(step.node || 'Root')} · ${esc(step.phase)}${info ? ' · ' + esc(info.status) + ' · ' + count : ''}
              ${info?.scientific_config_hash ? '<code>Scientific hash ' + esc(info.scientific_config_hash) + '</code>' : ''}
              ${info?.conditional_metrics?.length ? '<small>Conditional metrics · ' + esc(info.conditional_metrics.join(', ')) + '</small>' : ''}</li>`;
          }).join('')}</ol>`;
        render();
      } catch (exc) {
        plan.replaceChildren();
        if (key === last) throw exc;
      }
    }

    function draw(update) {
      const job = update.job;
      if (job.job_id !== selectedJob) return;
      const event = update.events.at(-1);
      const waiting = event?.event === 'waiting_for_gpu' && active(job);
      const status = waiting ? 'Waiting for GPU' : job.status;
      if (jobs.selectedOptions[0]) jobs.selectedOptions[0].textContent = job.id + ' · ' + job.status + ' · ' + job.job_id.slice(0, 8);
      $('#cancel-run').hidden = !active(job);
      $('#resume-run').hidden = !(job.experiment_id && ['failed', 'interrupted', 'lost'].includes(job.status));
      const rows = update.steps.map(step => {
        const stepEvent = update.events.filter(row => row.node === step.node && row.phase === step.phase).at(-1);
        const label = step.run_id ? 'finished' : stepEvent?.event.replace(/^step_/, '').replaceAll('_', ' ') || 'queued';
        let details = step.episodes !== undefined ? ` · ${step.episodes} ${step.episodes === 1 ? 'episode' : 'episodes'} saved` : '';
        if (step.loss?.length) {
          const values = step.loss, lo = Math.min(...values), span = Math.max(...values) - lo || 1;
          const points = values.map((loss, n) => `${n * 238 / Math.max(1, values.length - 1) + 1},${48 - (loss - lo) * 44 / span}`).join(' ');
          details += ` · loss ${values.at(-1).toPrecision(5)}<svg class="loss" viewBox="0 0 240 52" role="img" aria-label="Recent training loss"><polyline points="${points}"/></svg>`;
        }
        return `<li>${esc(step.node || 'Root')} · ${esc(step.phase)} · ${esc(label)}${details}</li>`;
      }).join('');
      progress.innerHTML = `<div class="section-bar"><strong>${esc(status)}</strong>${update.report ? `<a href="${esc(update.report)}" rel="noopener noreferrer" target="_blank">Open report ↗</a>` : ''}</div>
        <code>${esc(job.experiment_id || job.job_id)}</code><ul>${rows}</ul>${job.error ? `<p class="run-error">${esc(job.error)}</p>` : ''}`;
      const log = $('#run-log');
      const follow = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
      log.textContent = update.log.join('\n');
      log.hidden = !log.textContent;
      if (follow) log.scrollTop = log.scrollHeight;
    }
    async function watch(job) {
      stream?.abort();
      progress.replaceChildren();
      $('#run-log').textContent = '';
      $('#run-log').hidden = true;
      $('#cancel-run').hidden = true;
      $('#resume-run').hidden = true;
      selectedJob = job;
      if (!job || !dialog.open) return;
      stream = new AbortController();
      const signal = stream.signal;
      try {
        const response = await request(`jobs/${job}/events`, null, signal);
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        let buffer = '';
        while (!signal.aborted) {
          const {value, done} = await reader.read();
          if (done) break;
          buffer += value;
          const rows = buffer.split('\n\n');
          buffer = rows.pop();
          for (const row of rows) if (row.startsWith('data: ')) draw(JSON.parse(row.slice(6)));
        }
      } catch (exc) {
        if (!signal.aborted) error.textContent = 'Disconnected. Reopen Runs to reconnect. ' + exc.message;
      }
    }
    async function historyRows(preferred) {
      const rows = await request('jobs');
      jobs.replaceChildren(...rows.map(job => new Option(job.id + ' · ' + job.status + ' · ' + job.job_id.slice(0, 8), job.job_id)));
      $('#job-section').hidden = !rows.length;
      if (preferred && rows.some(job => job.job_id === preferred)) jobs.value = preferred;
      watch(jobs.value);
    }
    if (online) {
      $('.brand .version').textContent = 'CONNECTED';
      $('#connection-note').textContent = 'Local server · 127.0.0.1';
      $('#run').disabled = false;
      $('#run').title = 'Review the plan, start a workflow or reconnect to a job';
      $('#run').onclick = () => {
        sync();
        dialog.showModal();
        perform(async () => { await historyRows(selectedJob); if (!$('#export').disabled && !confirmed) await inspect(); });
      };
      dialog.addEventListener('close', () => stream?.abort());
      jobs.onchange = () => watch(jobs.value);
      target.onchange = () => selectTarget(target.value);
      $('#check-run').onclick = () => perform(inspect);
      start.onclick = () => perform(async () => {
        const confirmation = confirmed;
        confirmed = null;
        plan.replaceChildren();
        const row = await request('start', {...payload(), confirmation});
        await historyRows(row.job_id);
      });
      $('#cancel-run').onclick = async () => {
        const job = selectedJob;
        if (await confirmAction('Cancel this run?', 'OVLAB will interrupt active phases and keep their evidence.', 'Cancel run')) {
          perform(async () => { await request('cancel', {job}); await historyRows(job); });
        }
      };
      $('#resume-run').onclick = () => perform(async () => {
        const row = await request('resume', {job: selectedJob});
        await historyRows(row.job_id);
      });
    }
    return {options, selectTarget, sync};
  }
  global.OVLABRun = {open, mount, state};
})(window);
