'use strict';
const $ = id => document.getElementById(id);
const pages = {overview: 'Bài toán', setup: 'Cấu hình suy luận', results: 'Kết quả suy luận', experiments: 'Kết quả thực nghiệm', simulations: 'Mô phỏng phương pháp', history: 'Lịch sử'};
const statuses = {queued: 'Chờ worker', running: 'Đang xử lý', complete: 'Hoàn tất', failed: 'Lỗi', cancelled: 'Đã hủy'};
const modalities = {image: 'Ảnh', title: 'Tiêu đề', image_title: 'Ảnh + tiêu đề'};
const families = {
  zero: {title:'Zero-shot',description:'MetaCLIP2 đóng băng, prototype mô tả lớp, điểm ảnh và tiêu đề.'},
  contextual: {title:'Contextual zero-shot',description:'Suy luận cùng nhóm tham chiếu train cố định, không dùng nhãn của ảnh tải lên.'},
  fewshot: {title:'Few-shot',description:'Head độc lập cho 2-way và 6-way từ support có nhãn.'}
};
const selectedMethods = new Set(['clip_image_title']);
let catalog, activeJob = null, file = null, previewURL = null, polling = false, resultFilter = 'all';
let lastJobSnapshot = '', lastHistorySnapshot = '';
let workerHealth=null,selectedEvidenceMethod=null,lastEvidenceSnapshot='';
let demoCases = {samples: [], binary_samples: []}, selectedExample = null;
let stageImage = null, lastStageSig = '', runtimeState = 'online';
let homeJobId = null, homeBusy = false, runFrom = null, homeRegion = null, lastHomeSig = '';
const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
function familyOf(method) { return method.startsWith('fewshot_') ? 'fewshot' : method === 'contextual_zero' ? 'contextual' : 'zero'; }
function openView(name, focus = true) {
  if (!(name in pages)) name = 'overview';
  for (const key of Object.keys(pages)) $('view-' + key).hidden = key !== name;
  document.querySelectorAll('[data-page]').forEach(link => {
    if (link.dataset.page === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  document.body.dataset.view = name;
  $('current-section').textContent = pages[name];
  document.title = `${pages[name]} · VLM Classifier`;
  if (name === 'experiments') window.ExperimentCharts?.load();
  if (name === 'simulations') window.MethodSimulations?.init();
  if (focus) {
    $('view-' + name).querySelector('h1').focus({preventScroll: true});
    window.scrollTo({top: 0, behavior: 'auto'});
  }
}
function navigate(name) {
  if (location.hash !== '#view-' + name) location.hash = 'view-' + name;
  else openView(name);
}
async function api(path, body) {
  const options = {cache: 'no-store', signal: AbortSignal.timeout(path === '/api/connection' ? 55000 : 15000), headers: {}};
  if (body !== undefined) Object.assign(options, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Demo-Client': 'localhost'}, body: JSON.stringify(body)});
  const token = window.CloudConnection?.token();
  if (token) options.headers['X-Web-Session'] = token;
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) { const error = new Error(result.error || `HTTP ${response.status}`); error.status = response.status; throw error; }
  if (result.id && Array.isArray(result.rows)) {
    const images = new Map();
    for (const row of result.rows) {
      const metadata = row.record?.metadata, ref = metadata?.display_image_ref;
      if (!ref) continue;
      if (!images.has(ref.sha256)) {
        const pieces = [];
        for (let part = 0; part < ref.parts; part++) pieces.push((await api(`/api/jobs/${result.id}/display/${ref.sha256}/${part}`)).data);
        images.set(ref.sha256, pieces.join(''));
      }
      metadata.display_image = images.get(ref.sha256);
      delete metadata.display_image_ref;
    }
  }
  return result;
}
function error(message, global = false) {
  const area = $(global ? 'app-error' : 'form-error');
  area.textContent = message;
  area.hidden = !message;
  if (!global && $('home-error')) { $('home-error').textContent = message; $('home-error').hidden = !message; }
}
function applicable(method) {
  return true;
}
function workerSupports(method) {
  const methods = workerHealth?.capabilities?.methods;
  const tasks = workerHealth?.capabilities?.method_tasks?.[method.id];
  return !workerHealth?.online || ((!Array.isArray(methods) || methods.includes(method.id)) && (!Array.isArray(tasks) || tasks.includes($('task').value)));
}
function renderExamples() {
  const task = $('task').value;
  const samples = task === '2way' ? demoCases.binary_samples : demoCases.samples;
  $('demo-picker').replaceChildren();
  $('demo-count').textContent = `${samples.length} mẫu · ${task === '2way' ? 'Real / Fake' : 'Sáu lớp Fakeddit'}`;
  document.querySelectorAll('[data-demo-task]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.demoTask === task));
    button.disabled = ![...$('task').options].some(option => option.value === button.dataset.demoTask && !option.disabled);
  });
  renderHome();
  for (const sample of samples) {
    const button = el('button', undefined, 'demo-sample');
    button.type = 'button';
    button.dataset.sampleId = sample.id;
    button.setAttribute('aria-pressed', String(selectedExample === `${task}:${sample.id}`));
    button.setAttribute('aria-label', `Chọn mẫu ${sample.label}: ${sample.title}`);
    const image = el('img');
    image.src = `data:image/jpeg;base64,${sample.image_base64}`;
    image.alt = `Ảnh mẫu ${sample.label}`; image.loading = 'lazy'; image.width = 240; image.height = 150;
    button.append(image, el('strong', sample.label), el('span', sample.title, 'demo-title'), el('small', 'Chọn mẫu này'));
    button.onclick = () => pickSample(sample, task);
    $('demo-picker').append(button);
  }
}
function renderMethods() {
  const advancedOpen = $('methods').querySelector('details')?.open || false;
  $('methods').replaceChildren();
  for (const [key, family] of Object.entries(families)) {
    const methods = catalog.methods.filter(method => applicable(method) && familyOf(method.id) === key);
    if (!methods.length) continue;
    const group = el(key === 'control' ? 'details' : 'section', undefined, `method-group ${key}`);
    if (key === 'control') {
      group.open = advancedOpen;
      group.append(el('summary', `${family.title} · ${methods.length} cấu hình`));
    } else {
      const heading = el('div', undefined, 'method-group-header');
      heading.append(el('h3', family.title), el('p', family.description));
      group.append(heading);
    }
    const choices = el('div', undefined, 'choice-list method-options');
    for (const method of methods) {
      const label = el('label', undefined, 'method-option'), input = el('input');
      input.type = 'checkbox'; input.value = method.id; input.checked = selectedMethods.has(method.id);
      input.disabled = !workerSupports(method);
      if (input.disabled) { input.checked = false; selectedMethods.delete(method.id); }
      const copy = el('span');
      copy.append(el('strong', method.name), el('small', input.disabled ? 'Worker chưa nạp phương pháp này' : `${modalities[method.modality]} · Trực tiếp`));
      input.addEventListener('change', () => {
        input.checked ? selectedMethods.add(method.id) : selectedMethods.delete(method.id);
        count();
      });
      label.append(input, copy); choices.append(label);
    }
    group.append(choices); $('methods').append(group);
  }
  count();
}
function count() {
  const total = $('methods').querySelectorAll(':checked').length;
  $('method-count').textContent = `· ${total} đã chọn`;
  $('selection-count').textContent = total;
  $('backbone-count').textContent = $('backbones').querySelectorAll(':checked').length;
}
function setFile(next) {
  if (!next) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type) || next.size > 8 * 1024 * 1024) {
    file = null;
    $('image').value = '';
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = null;
    $('preview').removeAttribute('src'); $('preview').hidden = true;
    $('upload-prompt').hidden = false; $('file-name').textContent = 'Chưa chọn tệp';
    error('Định dạng ảnh: JPEG, PNG hoặc WebP; dung lượng tối đa 8 MB.'); return;
  }
  file = next;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = URL.createObjectURL(file);
  $('preview').src = previewURL; $('preview').hidden = false; $('upload-prompt').hidden = true;
  $('file-name').textContent = file.name; error('');
  homeJobId = null;
  updateRunHint();
  renderHome();
}
function base64File(value) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(new Error('Không đọc được tệp ảnh.'));
    reader.readAsDataURL(value);
  });
}
const percent = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
function seconds(value) {
  if (!Number.isFinite(value)) return '—';
  return value > 0 && value < .01 ? '< 0,01 s' : `${value.toFixed(2)} s`;
}
function details(row) {
  const area = $('details-body');
  area.replaceChildren(el('h3', row.name), el('p', `${catalog.backbones[row.backbone] || row.backbone} · Trực tiếp · ${modalities[row.modality]}`, 'detail-meta'));
  if (row.message) area.append(el('p', row.message, 'detail-notice'));
  if (row.note) area.append(el('p', row.note, 'detail-notice'));
  if (row.predicted) area.append(el('p', `Nhãn dự đoán: ${row.predicted}`));
  const scores = Object.entries(row.scores || {});
  if (scores.length) area.append(el('h3', 'Phân phối điểm theo lớp', 'detail-label'));
  for (const [name, score] of scores) {
    const line = el('div', undefined, 'score-row'), meter = el('meter');
    meter.min = 0; meter.max = 1; meter.value = score; meter.setAttribute('aria-label', name);
    line.append(el('span', name), meter, el('span', percent(score))); area.append(line);
  }
  if (row.variants?.length) {
    area.append(el('h3', 'Cấu hình lấy mẫu và seed', 'detail-label'));
    const wrap = el('div', undefined, 'variant-table-wrap'), table = el('table'), head = el('thead'), header = el('tr'), body = el('tbody');
    for (const name of ['Policy', 'Seed', 'Dự đoán', 'Điểm', 'Định tuyến']) { const th = el('th', name); th.scope = 'col'; header.append(th); }
    head.append(header);
    for (const variant of row.variants) {
      const tr = el('tr');
      for (const value of [variant.policy, variant.seed, variant.predicted, percent(variant.score), variant.route || '—']) tr.append(el('td', value));
      body.append(tr);
    }
    table.append(head, body); wrap.append(table); area.append(wrap);
  }
  if(row.record&&window.EvidenceUI)area.append(window.EvidenceUI.render(row.record));
  $('details').showModal();
}
function renderEvidence(){
  if(!$('evidence-panel')||!window.EvidenceUI)return;
  const rows=(activeJob?.rows||[]).filter(row=>row.status==='complete'&&row.record);
  $('evidence-panel').hidden=!rows.length;
  if(!rows.length){lastEvidenceSnapshot='';return;}
  if(!rows.some(row=>row.method===selectedEvidenceMethod))selectedEvidenceMethod=rows[0].method;
  const row=rows.find(row=>row.method===selectedEvidenceMethod),key=activeJob.id+':'+rows.map(item=>item.method).join(',')+':'+row.method+':'+JSON.stringify(row.record.evidence);
  if(key===lastEvidenceSnapshot)return;lastEvidenceSnapshot=key;
  const select=$('evidence-method');select.replaceChildren();
  for(const item of rows){const option=el('option',item.name);option.value=item.method;select.append(option);}select.value=selectedEvidenceMethod;
  select.onchange=()=>{selectedEvidenceMethod=select.value;lastEvidenceSnapshot='';renderEvidence();};
  $('evidence-content').replaceChildren(window.EvidenceUI.render(row.record));
}
function renderRows() {
  $('results').replaceChildren();
  const all = activeJob?.rows || [];
  const shown = all.filter(row => resultFilter === 'all' || familyOf(row.method) === resultFilter);
  $('row-count').textContent = `${shown.length} / ${all.length} kết quả`;
  $('table-wrap').hidden = !shown.length;
  $('filtered-empty').hidden = !all.length || !!shown.length;
  for (const [key, family] of Object.entries(families)) {
    const rows = shown.filter(row => familyOf(row.method) === key);
    if (!rows.length) continue;
    const groupRow = el('tr', undefined, `family-row ${key}`), groupHeading = el('th', family.title);
    groupHeading.colSpan = 6; groupHeading.scope = 'rowgroup';
    groupHeading.append(el('span', `${rows.length} kết quả`)); groupRow.append(groupHeading); $('results').append(groupRow);
    for (const row of rows) {
      const tr = el('tr'), method = el('td');
      method.append(el('strong', row.name), el('small', `${catalog.backbones[row.backbone] || row.backbone} · Trực tiếp`));
      const variant = [];
      if (row.policy) variant.push(row.policy);
      if (Number.isInteger(row.seed)) variant.push(`seed ${row.seed}`);
      if (variant.length) method.append(el('small', variant.join(' · ')));
      tr.append(method, el('td', modalities[row.modality] || '—'));
      if (row.status === 'complete') {
        const prediction = el('td'); prediction.append(el('span', row.predicted, `prediction ${row.predicted === 'Real' ? 'real' : row.predicted === 'Fake' ? 'fake' : ''}`));
        tr.append(prediction, el('td', percent(row.score), 'score'));
      } else {
        const reason = el('td', `${row.status === 'failed' ? 'Lỗi thực thi' : 'Không thực thi'}: ${row.message || 'Không có thông tin'}`, `reason ${row.status === 'failed' ? 'failed' : ''}`);
        reason.colSpan = 2; tr.append(reason);
      }
      tr.append(el('td', seconds(row.seconds), 'score'));
      const cell = el('td'), button = el('button', 'Chi tiết', 'detail-button');
      button.type = 'button'; button.setAttribute('aria-label', `Chi tiết ${row.name} ${row.backbone}`);
      button.onclick = () => details(row); cell.append(button); tr.append(cell); $('results').append(tr);
    }
  }
}
function render(job, force = false) {
  activeJob = job;
  const snapshot = JSON.stringify(job);
  if (snapshot === lastJobSnapshot && !force) return;
  lastJobSnapshot = snapshot;
  const rows = job.rows || [], pending = ['queued', 'running'].includes(job.status);
  $('result-context').hidden = false;
  $('result-subtitle').textContent = `${job.task === '2way' ? 'Nhị phân · Real / Fake' : 'Sáu lớp Fakeddit'} — ${job.title}`;
  $('job-status').textContent = statuses[job.status] || job.status;
  $('job-status').dataset.jobId=job.id;
  $('job-status').className = `chip ${job.status === 'complete' ? 'success' : job.status === 'failed' ? 'error' : 'neutral'}`;
  $('empty').hidden = true; $('job-progress').hidden = false; $('cancel').hidden = !pending;
  $('job-message').textContent = `${statuses[job.status] || job.status} · ${job.message || ''}`;
  const expected = job.expected || rows.length || 1;
  $('progress').value = pending ? Math.min(95, rows.length / expected * 100) : 100;
  $('completed-count').textContent = `${rows.filter(row => row.status === 'complete').length} / ${job.expected || rows.length || '—'}`;
  $('unavailable-count').textContent = rows.filter(row => row.status !== 'complete').length;
  $('total-time').textContent = seconds(job.elapsed_seconds);
  const encodings = Object.values(job.encoding_seconds || {}).filter(Number.isFinite);
  $('encoding-time').textContent = encodings.length ? seconds(encodings.reduce((sum, value) => sum + value, 0)) : '—';
  $('download').disabled = false;
  renderRows();
  renderStage(job);
  renderEvidence();
  renderHome();
}
async function refreshHistory() {
  const jobs = await api('/api/jobs'), snapshot = JSON.stringify(jobs);
  if (lastHistorySnapshot === snapshot) return;
  lastHistorySnapshot = snapshot; $('history').replaceChildren();
  if (!jobs.length) $('history').append(el('p', 'Chưa có yêu cầu.', 'empty-text'));
  for (const job of jobs) {
    const button = el('button', undefined, 'history-item'), text = el('span');
    text.append(el('strong', job.title), el('small', `${job.task === '2way' ? 'Nhị phân' : 'Sáu lớp'} · ${(job.rows || []).length} kết quả`));
    const time = el('time', new Date(job.created * 1000).toLocaleTimeString('vi-VN'));
    time.dateTime = new Date(job.created * 1000).toISOString();
    button.append(text, el('span', statuses[job.status] || job.status, 'chip neutral'), time);
    button.onclick = async () => {
      try { render(await api(`/api/jobs/${job.id}`)); navigate('results'); }
      catch (exc) { error(exc.message, true); }
    };
    $('history').append(button);
  }
}
function healthState(health) {
  const methodsBefore = JSON.stringify([workerHealth?.online, workerHealth?.capabilities?.methods, workerHealth?.capabilities?.method_tasks]);
  workerHealth=health;
  if (catalog && methodsBefore !== JSON.stringify([health.online, health.capabilities?.methods, health.capabilities?.method_tasks])) renderMethods();
  syncMode(health);
  if (health.mode === 'saved_examples') {
    if($('explain')){$('explain').checked=false;$('explanation-controls').hidden=true;}
    $('local-state').textContent = 'Kết quả thực nghiệm đã lưu';
    $('local-state').className = 'local-state connected';
    $('gpu-state').textContent = 'Đối chiếu kết quả';
    $('gpu-detail').textContent = health.message;
    $('gpu-state').closest('.runtime').classList.remove('online');
    $('connection-open').hidden = true;
    return;
  }
  const label = health.online ? ({ready: 'Worker sẵn sàng', loading: 'Worker đang nạp model', busy: 'Worker đang xử lý'}[health.state] || 'Worker đã kết nối') : 'Worker chưa kết nối';
  $('local-state').textContent = label;
  $('local-state').className = `local-state ${health.online ? 'connected' : 'disconnected'}`;
  $('gpu-state').textContent = health.online ? ({ready: 'GPU sẵn sàng', loading: 'Đang nạp model', busy: 'GPU đang xử lý'}[health.state] || 'Đã kết nối worker') : 'Chưa kết nối GPU';
  $('gpu-state').closest('.runtime').classList.toggle('online', health.online);
  $('gpu-detail').textContent = health.online ? (health.message || 'Đã nhận tín hiệu từ worker') : 'Chưa nhận được tín hiệu gần đây từ worker';
}
async function tick() {
  if (polling) return;
  if (catalog?.connection_mode === 'automatic') {
    if (!window.CloudConnection?.token()) {
      healthState({online: false, state: 'disconnected', message: 'Bấm Kết nối để bắt đầu'});
      return;
    }
    if (window.CloudConnection.monitoring()) return;
  }
  polling = true;
  try {
    try { healthState(await api('/api/health')); }
    catch {
      $('local-state').textContent = 'API local không phản hồi'; $('local-state').className = 'local-state disconnected';
      syncMode(null);
      $('gpu-state').textContent = 'Chưa xác định trạng thái worker';
      $('gpu-detail').textContent = 'Không truy cập được API local';
      $('gpu-state').closest('.runtime').classList.remove('online');
      return;
    }
    try {
      if (activeJob && ['queued', 'running'].includes(activeJob.status)) {
        const id = activeJob.id, latest = await api(`/api/jobs/${id}`);
        if (activeJob?.id === id) render(latest);
      }
      await refreshHistory(); error('', true);
    } catch (exc) { error(`Không cập nhật được dữ liệu phiên: ${exc.message}`, true); }
  } finally { polling = false; }
}
function bindInterface() {
  // Prevent native form submission if catalog loading fails.
  $('classify-form').onsubmit = event => event.preventDefault();
  $('classify-form').dataset.ready='false';
  $('run').disabled=true;
  // File selection must work even while catalog/sample assets are still loading.
  $('image').onchange = event => { selectedExample = null; setFile(event.target.files[0]); };
  $('image-change').onclick = () => $('image').click();
  const zone = $('upload-zone');
  zone.ondragover = event => { event.preventDefault(); zone.classList.add('dragover'); };
  zone.ondragleave = () => zone.classList.remove('dragover');
  zone.ondrop = event => {
    event.preventDefault(); zone.classList.remove('dragover');
    if (event.dataTransfer.files.length) { $('image').files = event.dataTransfer.files; setFile(event.dataTransfer.files[0]); }
  };
  window.EvidenceUI?.initEditor();
  window.addEventListener('hashchange', () => {
    if (location.hash.startsWith('#view-')) openView(location.hash.replace('#view-', ''));
  });
  openView(location.hash.replace('#view-', ''), false);
  document.querySelectorAll('.result-filters [data-family]').forEach(button => {
    button.onclick = () => {
      resultFilter = button.dataset.family;
      document.querySelectorAll('.result-filters [data-family]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      renderRows();
    };
  });
  $('connection-open').onclick = () => $('connection').showModal();
  $('connection-close').onclick = () => $('connection').close();
  $('connection').addEventListener('close', () => { $('connection-token').value = ''; $('token-box').hidden = true; $('connection-message').textContent = ''; });
  $('details-close').onclick = () => $('details').close();
  $('show-token').onclick = async () => {
    try {
      const info = await api('/api/connection', {});
      $('connection-token').value = info.token;
      $('gateway-address').textContent = `http://127.0.0.1:${info.worker_port}`;
      $('token-box').hidden = false;
    } catch (exc) { $('connection-message').textContent = exc.message; }
  };
  $('copy-token').onclick = async () => {
    try { await navigator.clipboard.writeText($('connection-token').value); $('connection-message').textContent = 'Đã sao chép token phiên.'; }
    catch { $('connection-message').textContent = 'Không truy cập được clipboard.'; }
  };
}
// ---- Trình bày cho buổi chia sẻ màn hình: chỉ thay đổi lớp hiển thị, không đổi API hay logic phân loại ----
const regimeTitles = {zero: 'Zero-shot cố định', contextual: 'Contextual (StatA)', fewshot: 'Few-shot head', saved: 'Kết quả đã lưu', other: 'Phương pháp'};
function regimeOf(method) {
  if (method.startsWith('fewshot_')) return 'fewshot';
  if (method.includes('context')) return 'contextual';
  if (method === 'recorded_result') return 'saved';
  if (method === 'clip_image_title') return 'zero';
  return 'other';
}
const svgNS = 'http://www.w3.org/2000/svg';
function labelIcon(kind) {
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 32 32'); svg.setAttribute('aria-hidden', 'true'); svg.setAttribute('class', 'verdict-icon');
  const circle = document.createElementNS(svgNS, 'circle'), path = document.createElementNS(svgNS, 'path');
  circle.setAttribute('cx', 16); circle.setAttribute('cy', 16); circle.setAttribute('r', 13);
  path.setAttribute('d', kind === 'real' ? 'm9.5 16.5 4.5 4.5 8.5-9.5' : 'm11 11 10 10m0-10-10 10');
  svg.append(circle, path); return svg;
}
function rememberStage(job) {
  if (stageImage?.url) URL.revokeObjectURL(stageImage.url);
  stageImage = file ? {id: job.id, url: URL.createObjectURL(file)} : null;
}
function verdictCard(group, rows, index) {
  const card = el('article', undefined, 'verdict'), saved = group === 'saved';
  card.style.setProperty('--i', index);
  const head = el('div', undefined, 'verdict-head');
  head.append(el('h3', group === 'saved' || group === 'other' ? rows[0].name : regimeTitles[group]));
  if (saved) head.append(el('span', 'Đã lưu · không phải suy luận trực tiếp', 'chip neutral'));
  card.append(head);
  for (const row of rows) {
    const line = el('div', undefined, 'verdict-line');
    if (row.status === 'complete') {
      const tone = row.predicted === 'Real' ? 'real' : row.predicted === 'Fake' ? 'fake' : 'class';
      line.classList.add(tone);
      const label = el('p', undefined, 'verdict-label');
      if (tone !== 'class') label.append(labelIcon(tone));
      label.append(el('span', row.predicted));
      line.append(label, el('p', `Điểm mô hình ${percent(row.score)}`, 'verdict-score'));
      if (group !== 'saved' && group !== 'other') line.append(el('p', row.name, 'verdict-method'));
    } else {
      line.classList.add('fail');
      line.append(el('p', row.status === 'failed' ? 'Lỗi thực thi' : 'Không thực thi', 'verdict-label'));
      line.append(el('p', row.message || 'Không có thông tin', 'verdict-score'));
    }
    card.append(line);
  }
  return card;
}
function renderStage(job) {
  const stage = $('stage'), rows = job.rows || [], pending = ['queued', 'running'].includes(job.status);
  stage.hidden = false;
  const image = $('stage-image');
  if (stageImage && stageImage.id === job.id) { image.src = stageImage.url; image.hidden = false; }
  else { image.removeAttribute('src'); image.hidden = true; }
  stage.classList.toggle('no-image', image.hidden);
  $('stage-task').textContent = job.task === '2way' ? '2-way · Real / Fake' : '6-way · Sáu lớp Fakeddit';
  $('stage-title').textContent = job.title || '';
  $('stage-status').textContent = statuses[job.status] || job.status;
  $('stage-status').className = `chip ${job.status === 'complete' ? 'success' : job.status === 'failed' ? 'error' : 'neutral'}`;
  const sig = [job.id, job.status, job.expected, image.hidden, ...rows.map(row => `${row.method}:${row.status}:${row.predicted}:${row.score}:${row.message || ''}`)].join('|');
  if (sig === lastStageSig) return;
  const firstPaint = !lastStageSig.startsWith(job.id + '|');
  lastStageSig = sig;
  const box = $('stage-verdicts'); box.replaceChildren();
  const order = ['zero', 'contextual', 'fewshot', 'saved', 'other'];
  let index = 0;
  for (const group of order) {
    const part = rows.filter(row => regimeOf(row.method) === group);
    if (part.length) box.append(verdictCard(group, part, index++));
  }
  const missing = Math.max(0, (job.expected || 0) - rows.length);
  if (pending) for (let i = 0; i < Math.max(1, missing); i++) {
    const wait = el('article', undefined, 'verdict waiting');
    wait.append(el('h3', statuses[job.status] || 'Đang xử lý'), el('p', job.message || 'Đang chờ kết quả từ worker', 'verdict-score'));
    box.append(wait);
  }
  if (!pending && !rows.length) box.append(el('p', 'Yêu cầu này chưa có dự đoán nào.', 'verdict-score'));
  box.classList.toggle('arrive', !pending && rows.length > 0 && firstPaint);
  if (box.classList.contains('arrive')) { box.classList.remove('arrive'); void box.offsetWidth; box.classList.add('arrive'); }
}
function syncMode(health) {
  const saved = health?.mode === 'saved_examples';
  runtimeState = !health ? 'api-offline' : saved ? 'saved' : health.online ? 'online' : 'worker-offline';
  document.body.dataset.runtime = runtimeState;
  const banner = $('mode-banner'), title = $('mode-banner-title'), text = $('mode-banner-text');
  banner.hidden = runtimeState === 'online';
  if (runtimeState === 'saved') {
    title.textContent = 'Đang ở chế độ xem kết quả đã lưu.';
    text.textContent = 'Không chạy mô hình mới. Nút chạy sẽ trả kết quả đã ghi cho mẫu có sẵn.';
  } else if (runtimeState === 'worker-offline') {
    title.textContent = 'Worker Kaggle chưa kết nối.';
    text.textContent = 'Chưa phân loại được ảnh mới. Mô phỏng và kết quả thực nghiệm đã lưu vẫn xem được, không cần worker.';
  } else if (runtimeState === 'api-offline') {
    title.textContent = 'API local không phản hồi.';
    text.textContent = 'Kiểm tra Docker rồi tải lại trang. Mô phỏng có thể vẫn mở được nếu trang đã tải xong.';
  }
  $('mode-banner-connect').hidden = runtimeState === 'saved' || !$('connection-open') || $('connection-open').hidden;
  $('run').textContent = runtimeState === 'saved' ? 'Xem kết quả đã lưu' : 'Chạy phân loại';
  updateRunHint();
  renderHome();
}
function runBlocker() {
  const noMethod = !$('methods').querySelector(':checked');
  if (!file && !$('title').value.trim()) return {text: 'Chọn một mẫu chạy thử hoặc nhập ảnh và tiêu đề.', hard: true};
  if (!file) return {text: 'Còn thiếu ảnh.', hard: true};
  if (!$('title').value.trim()) return {text: 'Còn thiếu tiêu đề.', hard: true};
  if (noMethod) return {text: 'Chọn ít nhất một phương pháp ở Cấu hình suy luận.', hard: true};
  if (runtimeState === 'worker-offline') return {text: 'Worker chưa kết nối: yêu cầu sẽ chờ đến khi worker sẵn sàng.', hard: false};
  if (runtimeState === 'api-offline') return {text: 'API local không phản hồi.', hard: true};
  return {text: '', hard: false};
}
function updateRunHint() {
  const hint = $('run-hint'); if (!hint) return;
  const text = runBlocker().text;
  hint.textContent = text; hint.hidden = !text;
  renderHome();
}
// ---- Trang Bài toán: ảnh, tiêu đề và tác vụ chính; kết quả và bằng chứng hiện ngay tại đây ----
function currentSamples() { return ($('task').value === '2way' ? demoCases.binary_samples : demoCases.samples) || []; }
function pickSample(sample, task) {
  const bytes = Uint8Array.from(atob(sample.image_base64), c => c.charCodeAt(0));
  const input = new File([bytes], sample.image, {type: 'image/jpeg'});
  const transfer = new DataTransfer(); transfer.items.add(input); $('image').files = transfer.files;
  selectedExample = `${task}:${sample.id}`;
  setFile(input); $('title').value = sample.title;
  window.EvidenceUI?.refreshTitle();
  updateRunHint();
  renderExamples();
  homeRegion = null;
  const photo = $('home-photo'), caption = document.querySelector('.home-caption');
  for (const node of [photo, caption]) { node.classList.remove('swap'); void node.offsetWidth; node.classList.add('swap'); }
  $('demo-selection').textContent = `Đã chọn mẫu ${sample.label}. Bấm “Chạy phân loại” để xem kết quả ${task}.`;
}
function runHome() {
  if (homeBusy) return;
  const blocker = runBlocker();
  if (blocker.hard) { error(blocker.text); return; }
  error(''); homeBusy = true; runFrom = 'home'; renderHome();
  $('classify-form').requestSubmit();
}
function bindHome() {
  document.querySelectorAll('[data-home-task]').forEach(button => {
    button.onclick = () => {
      if (button.disabled || $('task').value === button.dataset.homeTask) return;
      selectedExample = null; $('task').value = button.dataset.homeTask; $('task').onchange();
      homeJobId = null; const first = currentSamples()[0]; if (first) pickSample(first, $('task').value); else renderHome();
    };
  });
  $('home-run').onclick = runHome;
  $('home-again').onclick = () => {
    const samples = currentSamples(), index = samples.findIndex(sample => selectedExample === `${$('task').value}:${sample.id}`);
    homeJobId = null;
    if (samples.length > 1) pickSample(samples[(index + 1) % samples.length], $('task').value); else renderHome();
    $('home-photo').scrollIntoView({block: 'nearest', behavior: 'smooth'});
    runHome();
  };
  $('title').addEventListener('input', () => { homeJobId = null; renderHome(); });
}
const fmtDelta = value => Number.isFinite(value) ? `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(4).replace('.', ',')}` : '—';
function homeRegions(job) {
  const rows = (job?.rows || []).filter(row => row.status === 'complete' && row.record && window.EvidenceUI);
  for (const row of rows) {
    const record = row.record, size = record.metadata?.image_size || [], [width, height] = size;
    if (!(width > 0 && height > 0)) continue;
    const regions = window.EvidenceUI.measurements(record).filter(item => item.kind === 'image' && [item.x1, item.y1, item.x2, item.y2].every(Number.isFinite) && item.x1 >= 0 && item.y1 >= 0 && item.x2 > item.x1 && item.y2 > item.y1 && item.x2 <= width && item.y2 <= height);
    if (regions.length) return {row, regions, width, height};
  }
  return null;
}
function renderHomeEvidence(job, state) {
  const overlay = $('home-regions'), card = $('home-evidence');
  overlay.replaceChildren(); card.replaceChildren();
  overlay.dataset.selected = '';
  if (state !== 'result') { card.hidden = true; $('home-photo').classList.remove('has-regions'); return; }
  const found = homeRegions(job);
  card.hidden = false;
  card.append(el('h2', 'Bằng chứng ảnh hưởng'));
  if (!found) {
    $('home-photo').classList.remove('has-regions');
    card.append(el('p', 'Lần chạy này chưa có phép đo vùng ảnh. Bật phân tích ảnh ở Cấu hình suy luận và dùng worker hỗ trợ để xem vùng nào ảnh hưởng đến nhãn.', 'home-sub'));
    return;
  }
  $('home-photo').classList.add('has-regions');
  const {row, regions, width, height} = found, maxDelta = Math.max(...regions.map(item => Math.abs(item.delta)), 1e-12);
  const readout = el('p', 'Chọn một vùng trên ảnh hoặc trong danh sách để xem điểm trước và sau.', 'home-readout'); readout.setAttribute('role', 'status'); readout.setAttribute('aria-live', 'polite');
  const chips = el('div', undefined, 'home-region-chips'), cells = [], buttons = [];
  const choose = index => {
    homeRegion = index; overlay.dataset.selected = String(index);
    const item = regions[index];
    cells.forEach((cell, i) => cell.classList.toggle('sel', i === index)); buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
    overlay.classList.add('has-selection');
    readout.textContent = `Vùng ${index + 1}: trước ${fmtDelta(item.before).replace('+', '')}, sau ${fmtDelta(item.after).replace('+', '')}; Δ = ${fmtDelta(item.delta)}. ${item.delta > 0 ? 'Thành phần này nâng điểm nhãn.' : item.delta < 0 ? 'Thành phần này làm giảm điểm nhãn.' : 'Chưa đo được thay đổi điểm.'}`;
    readout.classList.remove('flash'); void readout.offsetWidth; readout.classList.add('flash');
  };
  regions.forEach((item, index) => {
    const cell = el('button', undefined, 'home-region'); cell.type = 'button';
    Object.assign(cell.style, {left: `${item.x1 / width * 100}%`, top: `${item.y1 / height * 100}%`, width: `${(item.x2 - item.x1) / width * 100}%`, height: `${(item.y2 - item.y1) / height * 100}%`});
    cell.style.setProperty('--w', (0.06 + 0.34 * Math.abs(item.delta) / maxDelta).toFixed(3));
    cell.setAttribute('aria-label', `Vùng ${index + 1}, thay đổi ${fmtDelta(item.delta)}`);
    cell.append(el('span', `${item.delta > 0 ? '+' : item.delta < 0 ? '−' : ''}${index + 1}`));
    cell.onclick = () => choose(index); overlay.append(cell); cells.push(cell);
  });
  [...regions.keys()].sort((a, b) => Math.abs(regions[b].delta) - Math.abs(regions[a].delta)).slice(0, 6).forEach(index => {
    const button = el('button', `Vùng ${index + 1} · Δ ${fmtDelta(regions[index].delta)}`, 'home-chip'); button.type = 'button'; button.setAttribute('aria-pressed', 'false');
    button.onclick = () => choose(index); chips.append(button); buttons[index] = button;
  });
  card.append(el('p', `Phương pháp: ${row.name}. Đỏ đậm là ảnh hưởng lớn; dấu + nâng điểm nhãn, dấu − làm giảm điểm nhãn.`, 'home-sub'), chips, readout);
  card.append(el('a', 'Xem cả cụm chữ và bảng đo đầy đủ', 'home-link-plain')); card.lastChild.href = '#view-results';
  const top = [...regions.keys()].sort((a, b) => Math.abs(regions[b].delta) - Math.abs(regions[a].delta))[0];
  if (homeRegion !== null && homeRegion < regions.length) choose(homeRegion); else choose(top);
}
function renderHome() {
  const home = $('home'); if (!home) return;
  const task = $('task').value, samples = currentSamples();
  const job = activeJob && activeJob.id === homeJobId ? activeJob : null;
  const pending = job && ['queued', 'running'].includes(job.status);
  const state = homeBusy && !job ? 'busy' : !job ? 'idle' : pending ? 'pending' : 'result';
  home.dataset.state = state;
  document.querySelectorAll('[data-home-task]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.homeTask === task));
    button.disabled = ![...$('task').options].some(option => option.value === button.dataset.homeTask && !option.disabled);
  });
  const image = $('home-image');
  if (previewURL && file) { if (image.getAttribute('src') !== previewURL) { image.onload = () => $('home-imgbox').style.setProperty('--ar', (image.naturalWidth / image.naturalHeight).toFixed(4)); image.src = previewURL; } image.hidden = false; }
  else { image.removeAttribute('src'); image.hidden = true; }
  $('home-placeholder').hidden = !image.hidden;
  $('home-imgbox').hidden = image.hidden;
  $('home-title').textContent = $('title').value.trim() || (file ? '' : 'Chưa có tiêu đề');
  const sample = samples.find(item => selectedExample === `${task}:${item.id}`), index = sample ? samples.indexOf(sample) : -1;
  $('home-origin').hidden = !sample; if (sample) $('home-origin').textContent = runtimeState === 'saved' ? 'Mẫu có sẵn · kết quả đã lưu' : 'Mẫu có sẵn';
  $('home-count').textContent = sample ? `Mẫu ${index + 1} / ${samples.length} · nhãn tham chiếu: ${sample.label}` : (file ? 'Ảnh do bạn chọn' : '');
  const strip = $('home-strip');
  if (strip.dataset.key !== `${task}:${samples.length}:${selectedExample}`) {
    strip.dataset.key = `${task}:${samples.length}:${selectedExample}`; strip.replaceChildren();
    samples.forEach(item => {
      const button = el('button', undefined, 'home-thumb'); button.type = 'button';
      button.setAttribute('aria-pressed', String(selectedExample === `${task}:${item.id}`)); button.setAttribute('aria-label', `Chọn mẫu ${item.label}: ${item.title}`);
      const thumb = el('img'); thumb.src = `data:image/jpeg;base64,${item.image_base64}`; thumb.alt = ''; thumb.width = 64; thumb.height = 44;
      button.append(thumb); button.onclick = () => pickSample(item, task); strip.append(button);
    });
  }
  $('home-mode').textContent = runtimeState === 'saved' ? 'Kết quả đã lưu' : runtimeState === 'online' ? 'Suy luận trực tiếp' : runtimeState === 'worker-offline' ? 'Chưa có worker' : 'API không phản hồi';
  $('home-worker').textContent = runtimeState === 'saved' ? 'Không cần' : runtimeState === 'online' ? 'Đã kết nối' : runtimeState === 'api-offline' ? 'Chưa xác định' : 'Chưa kết nối';
  $('home-task-name').textContent = task === '2way' ? '2-way · Real / Fake' : '6-way · Sáu lớp';
  const blocker = runBlocker(), run = $('home-run');
  run.textContent = homeBusy ? 'Đang gửi yêu cầu…' : runtimeState === 'saved' ? 'Xem kết quả đã lưu' : 'Bắt đầu phân loại';
  run.disabled = homeBusy || blocker.hard || !catalog;
  $('home-hint').textContent = blocker.text; $('home-hint').hidden = !blocker.text;
  $('home-start').hidden = state !== 'idle' && state !== 'busy'; $('home-status').hidden = state !== 'idle' && state !== 'busy';
  $('home-result').hidden = state !== 'pending' && state !== 'result';
  $('home-again-card').hidden = state !== 'result'; $('home-pending-links').hidden = state !== 'pending';
  if (job) {
    const sig = [job.id, job.status, ...(job.rows || []).map(row => `${row.method}:${row.status}:${row.predicted}:${row.score}`)].join('|');
    if (sig !== lastHomeSig) {
      lastHomeSig = sig;
      const box = $('home-verdicts'); box.replaceChildren();
      const order = ['zero', 'contextual', 'fewshot', 'saved', 'other']; let n = 0;
      for (const group of order) { const part = (job.rows || []).filter(row => regimeOf(row.method) === group); if (part.length) box.append(verdictCard(group, part, n++)); }
      if (pending) { const wait = el('article', undefined, 'verdict waiting'); wait.append(el('h3', statuses[job.status] || 'Đang xử lý'), el('p', job.message || 'Đang chờ kết quả từ worker', 'verdict-score')); box.append(wait); }
      if (!pending && !(job.rows || []).length) box.append(el('p', 'Yêu cầu này chưa có dự đoán nào.', 'verdict-score'));
      box.classList.remove('arrive'); void box.offsetWidth; if (!pending) box.classList.add('arrive');
      renderHomeEvidence(job, pending ? 'pending' : 'result');
    }
  } else { lastHomeSig = ''; renderHomeEvidence(null, 'idle'); }
}
function bindPresentation() {
  const button = $('present-toggle');
  const apply = on => {
    document.documentElement.dataset.present = on ? 'on' : 'off';
    button.setAttribute('aria-pressed', String(on));
    button.textContent = on ? 'Thoát trình chiếu' : 'Chế độ trình chiếu';
    try { sessionStorage.setItem('present-mode', on ? '1' : '0'); } catch { /* bộ nhớ phiên bị chặn */ }
  };
  let initial = false; try { initial = sessionStorage.getItem('present-mode') === '1'; } catch { /* bỏ qua */ }
  document.querySelectorAll('.sidebar nav a').forEach(link => { link.title = link.textContent.trim(); });
  apply(initial);
  button.onclick = () => apply(button.getAttribute('aria-pressed') !== 'true');
  $('mode-banner-connect').onclick = () => $('connection-open').click();
  const form = $('classify-form');
  form.addEventListener('input', updateRunHint); form.addEventListener('change', updateRunHint);
}
async function init() {
  bindInterface();
  bindPresentation();
  bindHome();
  catalog = await api('/api/catalog');
  if (catalog.connection_mode === 'automatic') window.CloudConnection?.bind({api, healthState});
  const supportedTasks = catalog.tasks || ['2way', '6way'];
  for (const option of $('task').options) option.disabled = !supportedTasks.includes(option.value);
  if (!supportedTasks.includes($('task').value)) $('task').value = supportedTasks[0] || '6way';
  if (!catalog.methods.some(method => selectedMethods.has(method.id))) selectedMethods.add(catalog.methods[0]?.id);
  for (const [key, name] of Object.entries(catalog.backbones)) {
    const label = el('label'), input = el('input');
    input.type = 'checkbox'; input.value = key; input.checked = key === 'metaclip2'; input.onchange = count;
    label.append(input, document.createTextNode(name)); $('backbones').append(label);
  }
  renderMethods();
  $('task').onchange = () => {
    renderMethods();
    renderExamples();
    $('demo-selection').textContent = '';
  };
  document.querySelectorAll('[data-demo-task]').forEach(button => {
    button.onclick = () => { $('task').value = button.dataset.demoTask; $('task').onchange(); };
  });
  $('pipeline').onchange = renderMethods;
  $('select-all').onclick = () => { catalog.methods.filter(method => applicable(method) && workerSupports(method)).forEach(method => selectedMethods.add(method.id)); renderMethods(); };
  $('select-none').onclick = () => { catalog.methods.filter(applicable).forEach(method => selectedMethods.delete(method.id)); renderMethods(); };
  $('classify-form').onsubmit = async event => {
    event.preventDefault(); error('');
    const methods = [...$('methods').querySelectorAll(':checked')].map(input => input.value);
    const backbones = [...$('backbones').querySelectorAll(':checked')].map(input => input.value);
    const explanation=window.EvidenceUI?.options()||{explain:false,language:'und',spans:[]};
    if (!file || !methods.length || !backbones.length) { error('Chọn ảnh, ít nhất một phương pháp và một backbone để chạy phân loại.'); return; }
    if(explanation.explain&&workerHealth?.online&&workerHealth.capabilities?.explanations!==true){error('Worker đang kết nối chưa hỗ trợ phân tích ảnh/cụm chữ. Hãy cập nhật notebook worker; hoặc tắt phân tích để chỉ dự đoán.');return;}
    $('run').disabled = true;
    try {
      const image = await base64File(file);
      const picture = window.CloudConnection?.enabled() && image.length > 1024 * 1024
        ? {image_upload: await window.CloudConnection.upload(image)} : {image};
      const job = await api('/api/jobs', {...picture, title: $('title').value, task: $('task').value, pipeline: $('pipeline').value, methods, backbones,...explanation});
      rememberStage(job);
      homeJobId = runFrom === 'home' ? job.id : null;
      render(job); if (runFrom !== 'home') navigate('results'); await tick();
    } catch (exc) { error(exc.message); }
    finally { $('run').disabled = false; runFrom = null; homeBusy = false; renderHome(); }
  };
  $('cancel').onclick = async () => {
    const id = activeJob?.id; if (!id) return;
    try { const job = await api(`/api/jobs/${id}/cancel`, {}); if (activeJob?.id === id) render(job); await refreshHistory(); }
    catch (exc) { error(exc.message, true); }
  };
  $('download').onclick = () => {
    if (!activeJob) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(activeJob, null, 2)], {type: 'application/json'})), anchor = el('a');
    anchor.href = url; anchor.download = `vlm-demo-${activeJob.id}.json`; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  await tick(); setInterval(tick, catalog.connection_mode === 'automatic' ? 5000 : 2000);
  $('classify-form').dataset.ready='true';
  $('run').disabled=false;
  // Optional gallery images must not delay binding or readiness of the real form.
  try {
    demoCases = await api('/demo-cases.json');
    renderExamples();
    if (!file) { const first = (($('task').value === '2way' ? demoCases.binary_samples : demoCases.samples) || [])[0]; if (first) pickSample(first, $('task').value); }
  } catch (exc) {
    $('demo-selection').textContent = `Không tải được mẫu: ${exc.message}. Bạn vẫn có thể chọn ảnh của mình.`;
  }
}
init().catch(exc => { error(`Không khởi tạo được giao diện: ${exc.message}`, true); $('local-state').textContent = 'Không tải được cấu hình'; });
