'use strict';
const $ = (s, r = document) => r.querySelector(s);
const state = { cfg: null, file: null, mode: 'footage', quality: 'draft', jobId: null, viewer: null, logOffset: 0, poll: null };

function esc(s) { return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function fmtBytes(n) { const u = ['B', 'KB', 'MB', 'GB']; let i = 0; while (n >= 1024 && i < 3) { n /= 1024; i++; } return n.toFixed(i ? 1 : 0) + ' ' + u[i]; }
function fmtTime(t) { return t ? new Date(t * 1000).toLocaleString() : '—'; }
function fmtDur(s) { s = Math.round(s); return s >= 60 ? Math.floor(s / 60) + 'm ' + (s % 60) + 's' : s + 's'; }
async function api(path, opts) {
  const r = await fetch('/api' + path, opts);
  if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail || d; } catch (e) { } throw new Error(d); }
  return r.json();
}

// ---------------------------------------------------------------- navigation
function show(view) {
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('hidden', v.id !== 'view-' + view));
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.view === view));
  if (view === 'library') refreshJobs();
  if (view === 'engines') renderEngines();
  if (view === 'library' || view === 'engines') renderStorage();
  window.dispatchEvent(new CustomEvent('spatial3d:view', { detail: view }));
}
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => show(t.dataset.view)));

function openJob(id) { state.jobId = id; state.logOffset = 0; lastDetailKey = ''; show('library'); refreshJobs(true); }
window.Spatial3DApp = { openJob };

// ------------------------------------------------------------------- new job
function renderModes() {
  const box = $('#modes'); box.innerHTML = '';
  for (const [key, m] of Object.entries(state.cfg.modes)) {
    if (m.group !== 'reconstruction') continue;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'card' + (key === state.mode ? ' sel' : '') + (m.available ? '' : ' off');
    b.innerHTML = `<b>${esc(m.label)}</b><small>${esc(m.desc)}</small>` + (m.available ? '' : `<em>Missing: ${esc(m.missing.join(', '))}</em>`);
    b.addEventListener('click', () => { if (!m.available) { state.mode = key; renderModes(); updateStart(); return; } state.mode = key; renderModes(); updateStart(); });
    box.appendChild(b);
  }
}
function renderPresets() {
  const box = $('#presets'); box.innerHTML = '';
  for (const [key, p] of Object.entries(state.cfg.presets)) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = p.label; b.className = key === state.quality ? 'sel' : '';
    b.addEventListener('click', () => { state.quality = key; renderPresets(); });
    box.appendChild(b);
  }
  const p = state.cfg.presets[state.quality];
  $('#presetInfo').innerHTML = [
    ['Frame extraction', p.fps + ' FPS max'], ['Maximum images', p.max_frames],
    ['Maximum image dimension', p.max_dim + ' px'], ['Target training iterations', p.iterations.toLocaleString()],
    ['Target splat limit', p.splat_limit.toLocaleString()], ['Resource demand', p.demand],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
}
function updateStart() {
  const m = state.cfg.modes[state.mode];
  const note = $('#startNote');
  if (!m.available) { note.classList.remove('hidden'); note.innerHTML = `<b>${esc(m.label)}</b> needs engines that are not installed: ${esc(m.missing.join(', '))}. See the Engines tab.`; }
  else note.classList.add('hidden');
  $('#start').disabled = !(state.file && m.available);
}
function setFile(f) {
  if (!f) return;
  const ok = /\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(f.name);
  $('#startErr').textContent = ok ? '' : 'Unsupported file type.';
  if (!ok) return;
  state.file = f;
  $('#drop').classList.add('has');
  $('#dropTitle').textContent = f.name;
  $('#dropSub').textContent = fmtBytes(f.size) + ' · click to change';
  updateStart();
}
function initDrop() {
  const drop = $('#drop'), input = $('#file');
  drop.addEventListener('click', e => { if (e.target !== input) { e.preventDefault(); input.click(); } });
  drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  input.addEventListener('change', () => setFile(input.files[0]));
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
}
function startJob() {
  const fd = new FormData();
  fd.append('video', state.file);
  fd.append('mode', state.mode); fd.append('quality', state.quality);
  fd.append('name', $('#optName').value);
  fd.append('matcher', $('#optMatcher').value); fd.append('camera_model', $('#optCamera').value);
  fd.append('overlap', $('#optOverlap').value || 15);
  fd.append('blur_threshold', $('#optBlur').value); fd.append('dup_threshold', $('#optDup').value);
  fd.append('max_frames', $('#optFrames').value || 0); fd.append('max_dim', $('#optDim').value || 0);
  fd.append('iterations', $('#optIter').value || 0);
  $('#start').disabled = true; $('#startErr').textContent = '';
  const bar = $('#uploadBar'); bar.classList.remove('hidden');
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/jobs');
  xhr.upload.onprogress = e => {
    if (!e.lengthComputable) return;
    const p = Math.round(100 * e.loaded / e.total);
    $('i', bar).style.width = p + '%'; $('span', bar).textContent = 'Uploading ' + p + '%';
  };
  xhr.onload = () => {
    bar.classList.add('hidden'); updateStart();
    let body = {}; try { body = JSON.parse(xhr.responseText); } catch (e) { }
    if (xhr.status >= 200 && xhr.status < 300) { openJob(body.id); }
    else $('#startErr').textContent = body.detail || ('Upload failed (' + xhr.status + ')');
  };
  xhr.onerror = () => { bar.classList.add('hidden'); updateStart(); $('#startErr').textContent = 'Network error while uploading.'; };
  xhr.send(fd);
}

// ----------------------------------------------------------------- library
async function renderStorage() {
  try {
    const st = await api('/storage'), gb = b => (b / 2 ** 30).toFixed(1);
    const low = st.free_bytes < 20 * 2 ** 30;
    const txt = `Data drive: ${gb(st.free_bytes)} GiB free of ${gb(st.total_bytes)} GiB · projects and flights use ${gb(st.app_data_bytes)} GiB`;
    ['#storageLine', '#storageLine2'].forEach(id => { const e = $(id); if (e) { e.textContent = txt + (low ? ' — low on space: delete old projects before large jobs' : ''); e.classList.toggle('err', low); } });
  } catch (e) { }
}

async function refreshJobs(selectFirst) {
  let jobs;
  try { jobs = await api('/jobs'); } catch (e) { return; }
  const active = jobs.filter(j => j.status === 'queued' || j.status === 'running').length;
  const badge = $('#jobBadge'); badge.textContent = active; badge.classList.toggle('hidden', !active);
  $('#noJobs').classList.toggle('hidden', jobs.length > 0);
  const ul = $('#jobList'); ul.innerHTML = '';
  jobs.forEach(j => {
    const li = document.createElement('li'); li.className = j.id === state.jobId ? 'sel' : '';
    li.innerHTML = `<b>${esc(j.name)}</b><span class="pill ${j.status}">${j.status}</span><small>${esc(state.cfg.modes[j.mode]?.label || j.mode)} · ${fmtTime(j.created)}</small>`;
    li.addEventListener('click', () => { state.jobId = j.id; state.logOffset = 0; refreshJobs(); loadDetail(true); });
    ul.appendChild(li);
  });
  if (!state.jobId && jobs.length && selectFirst !== false) state.jobId = jobs[0].id;
  if (state.jobId && jobs.some(j => j.id === state.jobId)) await loadDetail();
  else if (!jobs.length) $('#jobDetail').innerHTML = '<p class="hint">No projects yet.</p>';
  clearTimeout(state.poll);
  const library = !$('#view-library').classList.contains('hidden');
  if (library || active) state.poll = setTimeout(() => refreshJobs(false), active ? 1500 : 5000);
}

let lastDetailKey = '';
async function loadDetail(force) {
  let j;
  try { j = await api('/jobs/' + state.jobId); } catch (e) { $('#jobDetail').innerHTML = '<p class="hint">Project not found.</p>'; state.jobId = null; return; }
  const key = j.id + j.status;
  const box = $('#jobDetail');
  if (force || key !== lastDetailKey || !$('#jdLog')) { lastDetailKey = key; renderDetail(j); if (force) state.logOffset = 0; }
  // live parts
  const bar = $('#jdBar'); if (bar) { $('i', bar).style.width = Math.round(j.progress * 100) + '%'; $('span', bar).textContent = j.stage + ' · ' + Math.round(j.progress * 100) + '%' + (j.queue_position ? ' · queue #' + j.queue_position : ''); }
  const lg = await api(`/jobs/${j.id}/log?offset=${state.logOffset}`);
  if (lg.text) { const pre = $('#jdLog'); const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20; pre.textContent += lg.text; if (atEnd) pre.scrollTop = pre.scrollHeight; }
  state.logOffset = lg.offset;
}

function renderDetail(j) {
  const m = state.cfg.modes[j.mode] || { label: j.mode };
  const running = j.status === 'queued' || j.status === 'running';
  const dl = j.artifacts.filter(a => !a.path.startsWith('samples/')).map(a =>
    `<a href="/api/jobs/${j.id}/files/${encodeURI(a.path)}?download=true">${esc(a.path)} · ${fmtBytes(a.size)}</a>`).join('');
  $('#jobDetail').innerHTML = `
    <h2>${esc(j.name)}</h2>
    <div><span class="pill ${j.status}">${j.status}</span><small class="hint">${esc(m.label)} · ${esc(j.quality)} · created ${fmtTime(j.created)}</small></div>
    <div class="bar" id="jdBar" style="margin-top:12px"><i></i><span></span></div>
    ${j.error ? `<div class="verdict ${j.status === 'partial' ? 'warn' : 'bad'}"><b>${j.status === 'partial' ? 'Partially complete' : j.status === 'interrupted' ? 'Interrupted' : 'Failed'}:</b> ${esc(j.error)}</div>` : ''}
    ${outputsHtml(j)}
    <div class="row">
      ${running ? '<button class="ghost danger" id="btnCancel">Cancel job</button>' : '<button class="ghost danger" id="btnDelete">Delete project</button>'}
      ${['partial', 'failed', 'cancelled', 'interrupted'].includes(j.status) ? `<button class="primary" id="btnRetry" title="Re-runs the job; finished stages whose inputs are unchanged are reused">Retry${j.mode === 'track' || j.mode === 'train' ? '' : ' (resume)'}</button>` : ''}
    </div>
    <div id="jdReport"></div>
    <div id="jdViewer"></div>
    ${dl ? `<h3>Exports</h3><div class="dl">${dl}</div>` : ''}
    <h3>Log</h3><pre class="log" id="jdLog"></pre>`;
  const rt = $('#btnRetry'); if (rt) rt.onclick = async () => { rt.disabled = true; await api(`/jobs/${j.id}/retry`, { method: 'POST' }).catch(e => alert(e.message)); state.logOffset = 0; lastDetailKey = ''; refreshJobs(false); loadDetail(true); };
  const c = $('#btnCancel'); if (c) c.onclick = async () => { await api(`/jobs/${j.id}/cancel`, { method: 'POST' }).catch(e => alert(e.message)); refreshJobs(false); };
  const d = $('#btnDelete'); if (d) d.onclick = async () => { if (!confirm('Delete this project and all its files?')) return; await api('/jobs/' + j.id, { method: 'DELETE' }).catch(e => alert(e.message)); state.jobId = null; refreshJobs(); };
  state.viewer = null;
  if (j.mode === 'track') { Spatial3DTrack.renderTrackDetail(j); return; }
  if (j.mode === 'train') { Spatial3DAI.renderTrainDetail(j); return; }
  if (j.artifacts.some(a => a.path === 'report.json')) renderReport(j);
  if (j.artifacts.some(a => a.path === 'scene.json')) renderViewer(j);
}

function outputsHtml(j) {
  const o = j.summary && j.summary.outputs; if (!o) return '';
  return `<h3>Requested outputs</h3><ul class="outs">${Object.entries(o).map(([f, v]) => v === 'ok'
    ? `<li class="ok">✓ ${esc(f)}</li>` : `<li class="bad">✗ ${esc(f)} — ${esc(v)}</li>`).join('')}</ul>`;
}

async function renderReport(j) {
  const r = await (await fetch(`/api/jobs/${j.id}/files/report.json`)).json();
  const s = r.stats, v = r.video, a = r.assessment;
  const facts = [
    ['Video duration', fmtDur(v.duration)], ['Resolution', v.width + ' × ' + v.height], ['Frame rate', v.fps.toFixed(2) + ' fps'],
    ['Sampling', r.sampling.fps + ' fps'], ['Extracted frames', s.extracted], ['Retained frames', s.kept],
    ['Retained', s.kept_pct + '%'], ['Duplicates', s.duplicate_pct + '%'], ['Blurry', s.blurry_pct + '%'],
    ['Frame overlap', (r.overlap.verdict || '—').replace(/_/g, ' ')],
  ];
  const sum = j.summary || {};
  if (sum.registered_images != null) facts.push(['Registered cameras', `${sum.registered_images} / ${sum.input_images} (${sum.registration_pct}%)`], ['Sparse points', sum.sparse_points.toLocaleString()], ['Reprojection error', sum.mean_reprojection_error + ' px']);
  const cls = a.level === 'ok' ? '' : a.level;
  $('#jdReport').innerHTML = `<h3>Footage report</h3>
    <dl class="facts">${facts.map(([k, x]) => `<div><dt>${k}</dt><dd>${esc(x)}</dd></div>`).join('')}</dl>
    <div class="verdict ${cls}"><b>${a.level === 'ok' ? 'No problems detected' : a.level === 'warn' ? 'Warnings' : 'Footage likely unsuitable'}</b>
      <ul>${a.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>
      <small class="hint">${esc(r.disclaimer)}</small></div>
    ${r.samples.length ? `<div class="samples">${r.samples.map(n => `<img loading="lazy" alt="sample frame" src="/api/jobs/${j.id}/files/samples/${n}">`).join('')}</div>` : ''}`;
}

async function renderViewer(j) {
  const kinds = [['scene.json', 'Sparse (SfM)'], ['scene_dense.json', 'Dense cloud (OpenMVS)'], ['scene_splat.json', 'Splat centres (Brush)']]
    .filter(([f]) => j.artifacts.some(a => a.path === f));
  const has = f => kinds.some(([k]) => k === f);
  const best = has('scene_dense.json') ? 'scene_dense.json' : has('scene_splat.json') ? 'scene_splat.json' : 'scene.json';
  $('#jdViewer').innerHTML = `<h3>3D map &amp; camera path</h3>
    ${kinds.length > 1 ? `<div class="seg" id="vKinds">${kinds.map(([f, l]) => `<button data-f="${f}" class="${f === best ? 'sel' : ''}">${l}</button>`).join('')}</div>` : ''}
    <p class="hint">Drag to orbit · Shift/right-drag to pan · wheel to zoom. XY/XZ/YZ are unaligned orthographic projections, not a measured floor plan. Scale is arbitrary (monocular). Previews are down-sampled; download the PLY/OBJ for the full model.</p>
    <div class="viewer" id="vhost"></div>`;
  const load = async f => {
    try {
      const scene = await (await fetch(`/api/jobs/${j.id}/files/${f}`)).json();
      if (!state.viewer) state.viewer = new Spatial3DViewer($('#vhost'));
      state.viewer.setScene(scene);
      document.querySelectorAll('#vKinds button').forEach(b => b.classList.toggle('sel', b.dataset.f === f));
    } catch (e) { $('#jdViewer').insertAdjacentHTML('beforeend', `<p class="err">Could not load scene: ${esc(e.message)}</p>`); }
  };
  document.querySelectorAll('#vKinds button').forEach(b => b.addEventListener('click', () => load(b.dataset.f)));
  load(best);
}

// ----------------------------------------------------------------- engines
function renderEngines() {
  const tb = $('#engineTable tbody'); tb.innerHTML = '';
  for (const [k, e] of Object.entries(state.cfg.engines)) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${esc(k)}</td><td class="${e.available ? 'ok' : 'miss'}">${e.available ? '✓ available' : '✗ missing'}</td><td>${esc(e.path || e.hint)}</td>`;
    tb.appendChild(tr);
  }
  api('/gpu').then(g => {
    $('#gpuPref').textContent = g.preferred ? `${g.preferred}${g.found ? ' (' + g.found + ')' : ' — not found, CPU fallback'}` : 'none (CPU only)';
    $('#gpuTable tbody').innerHTML = g.assignments.map(a => `<tr><td>${esc(a.task)}</td><td class="${/CPU/.test(a.device) ? '' : 'ok'}">${esc(a.device)}</td><td>${esc(typeof a.how === 'object' && a.how ? Object.entries(a.how).map(([k, v]) => k + '=' + v).join(' ') : a.how || '')}</td></tr>`).join('');
    $('#gpuList').textContent = 'Detected: ' + (g.vulkan.length ? g.vulkan.map(d => `Vulkan GPU${d.index} ${d.name}`).join(' · ') : 'no Vulkan devices') + (g.directx.length ? ' | DirectX ' + g.directx.map(d => `#${d.index} ${d.name}`).join(' · ') : '');
  }).catch(e => { $('#gpuTable tbody').innerHTML = `<tr><td colspan="3" class="err">${esc(e.message)}</td></tr>`; });
}

// -------------------------------------------------------------------- init
async function init() {
  try { state.cfg = await api('/config'); }
  catch (e) { document.body.insertAdjacentHTML('afterbegin', `<p class="err" style="padding:20px">Cannot reach backend: ${esc(e.message)}</p>`); return; }
  $('#optMatcher').innerHTML = state.cfg.matchers.map(m => `<option>${m}</option>`).join('');
  $('#optCamera').innerHTML = state.cfg.camera_models.map(m => `<option>${m}</option>`).join('');
  $('#optBlur').value = state.cfg.defaults.blur_threshold; $('#optDup').value = state.cfg.defaults.dup_threshold;
  renderModes(); renderPresets(); initDrop(); updateStart(); Spatial3DTrack.initPicker();
  $('#start').addEventListener('click', startJob);
  refreshJobs(false);
}
init();
