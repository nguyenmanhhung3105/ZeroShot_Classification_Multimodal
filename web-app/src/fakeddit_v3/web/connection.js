/* Connection UI only. No Kaggle credentials or infrastructure identifiers reach this module. */
'use strict';
window.CloudConnection = (() => {
  let session = null, heartbeatTimer = null, monitorTimer = null, pending = false, generation = 0;
  let api, healthState, active = false, lastPhase = null, currentStep = 0;
  const $ = id => document.getElementById(id);
  const phaseStep = {starting: 0, queued: 1, preparing: 2, loading: 2, ready: 3, busy: 3};
  const failurePhases = new Set(['failed', 'lost', 'stopping', 'disconnected']);

  function render(state) {
    if (state.phase !== lastPhase) {
      $('connection-progress-message').textContent = state.message || 'Đang chờ phản hồi';
      lastPhase = state.phase;
    }
    if (state.phase in phaseStep) currentStep = phaseStep[state.phase];
    const current = currentStep;
    document.querySelectorAll('#connection-progress li').forEach((item, index) => {
      const done = state.online ? true : current > index;
      item.classList.toggle('is-complete', done);
      item.classList.toggle('is-current', !done && current === index);
      item.classList.toggle('is-error', !done && current === index && failurePhases.has(state.phase));
      if (!done && current === index) item.setAttribute('aria-current', 'step');
      else item.removeAttribute('aria-current');
      item.querySelector('.connection-step-number').textContent = done ? '✓' : String(index + 1);
      item.querySelector('.connection-step-state').textContent = done ? 'Hoàn tất' : current === index ? (failurePhases.has(state.phase) ? 'Chưa hoàn tất' : 'Đang thực hiện') : 'Chờ';
    });
    $('connection-retry').hidden = !failurePhases.has(state.phase);
    healthState(state);
    if (state.online && ['ready', 'busy'].includes(state.phase)) {
      clearTimeout(monitorTimer);
      pending = false;
      $('connection-open').disabled = false;
      if ($('connection').open) $('connection').close();
    }
  }

  function clearSession() {
    session = null;
    clearTimeout(heartbeatTimer);
    heartbeatTimer = null;
  }

  async function keepAlive() {
    if (!session) return;
    try { render(await api('/api/connection/heartbeat', {})); }
    catch (error) {
      if (error.status === 401) clearSession();
      render({phase: 'lost', online: false, message: error.message});
    }
    if (session) heartbeatTimer = setTimeout(keepAlive, 20000);
  }

  async function monitor(mine) {
    if (!pending || mine !== generation || !$('connection').open) return;
    try {
      const state = await api('/api/health');
      if (mine !== generation) return;
      render(state);
      if (failurePhases.has(state.phase)) pending = false;
    } catch (error) {
      if (error.status === 401) clearSession();
      render({phase: 'lost', online: false, message: error.message});
      pending = false;
    }
    $('connection-open').disabled = pending;
    if (pending) monitorTimer = setTimeout(() => monitor(mine), 5000);
  }

  async function connect() {
    if (pending) {
      if (!$('connection').open) $('connection').showModal();
      clearTimeout(monitorTimer);
      monitorTimer = setTimeout(() => monitor(generation), 5000);
      return;
    }
    if (!$('connection').open) $('connection').showModal();
    pending = true;
    const mine = ++generation;
    $('connection-open').disabled = true;
    render({phase: 'starting', online: false, message: 'Đang gửi yêu cầu kết nối'});
    try {
      const state = await api('/api/connection', {});
      session = state.session;
      if (mine !== generation) return;
      render(state);
      clearTimeout(heartbeatTimer);
      heartbeatTimer = setTimeout(keepAlive, 20000);
      if (pending && !failurePhases.has(state.phase)) monitorTimer = setTimeout(() => monitor(mine), 5000);
      else pending = false;
    } catch (error) {
      if (error.status === 401) clearSession();
      render({phase: 'failed', online: false, message: error.message});
      pending = false;
    }
    $('connection-open').disabled = pending;
  }

  function closeTab() {
    if (!session) return;
    const data = JSON.stringify({session});
    // Keep the grant in memory only; no localStorage, URL, logs or notebook account key.
    try {
      const sent = navigator.sendBeacon('/api/connection/disconnect', new Blob([data], {type: 'application/json'}));
      if (!sent) fetch('/api/connection/disconnect', {method: 'POST', body: data, headers: {'Content-Type': 'application/json'}, keepalive: true}).catch(() => {});
    } catch { /* Expiring heartbeat remains the fallback when the browser cannot send a beacon. */ }
    clearSession();
    clearTimeout(monitorTimer);
    pending = false;
    ++generation;
  }

  function bind(options) {
    if (active) return;
    active = true;
    ({api, healthState} = options);
    $('connection-manual').hidden = true;
    $('connection-automatic').hidden = false;
    $('connection-open').onclick = connect;
    $('connection-retry').onclick = connect;
    $('connection-close').onclick = () => $('connection').close();
    $('connection-disconnect').onclick = async () => {
      try { if (session) await api('/api/connection/disconnect', {session}); }
      catch (error) { $('connection-progress-message').textContent = error.message; return; }
      clearSession();
      clearTimeout(monitorTimer);
      pending = false;
      ++generation;
      $('connection-open').disabled = false;
      render({phase: 'disconnected', online: false, message: 'Đã ngắt phiên của bạn'});
    };
    $('connection').addEventListener('close', () => {
      clearTimeout(monitorTimer);
      // Closing the popup leaves the browser session alive; closing the tab disconnects it.
      $('connection-open').disabled = false;
    });
    window.addEventListener('pagehide', closeTab);
    window.addEventListener('pageshow', event => {
      if (event.persisted) render({phase: 'disconnected', online: false, message: 'Bấm Kết nối để mở lại phiên'});
    });
  }

  async function upload(image) {
    const size = 768 * 1024;
    const id = crypto.randomUUID().replaceAll('-', '');
    const parts = Math.ceil(image.length / size);
    for (let i = 0; i < parts; i++) await api(`/api/uploads/${id}/${i}`, {data: image.slice(i * size, (i + 1) * size)});
    return {id, parts};
  }

  return {bind, token: () => session, enabled: () => active, monitoring: () => pending && $('connection').open, upload};
})();
