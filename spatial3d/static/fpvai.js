'use strict';
/* Recorded-flight library, RL training form, trained-policy list and training-job detail view. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmtBytes = n => { const u = ['B', 'KB', 'MB', 'GB']; let i = 0; while (n >= 1024 && i < 3) { n /= 1024; i++; } return n.toFixed(i ? 1 : 0) + ' ' + u[i]; };
  const fmtTime = t => t ? new Date(t * 1000).toLocaleString() : '—';
  async function api(path, opts) {
    const r = await fetch('/api' + path, opts);
    if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail || d; } catch (e) { } throw new Error(d); }
    return r.json();
  }
  let flights = [];

  // ------------------------------------------------------------------ flights
  async function refresh() {
    try { flights = await api('/flights'); } catch (e) { return; }
    renderFlights(); renderAIFlights();
  }
  function renderFlights() {
    const box = $('#flightList'); if (!box) return;
    const tot = flights.reduce((a, f) => a + f.summary.armed_s, 0), gates = flights.reduce((a, f) => a + f.summary.gates, 0);
    $('#flightSummary').textContent = flights.length ? `${flights.length} flights · ${Math.round(tot)} s airborne · ${gates} gates flown` : 'No flights yet — arm in the simulator and fly.';
    box.innerHTML = flights.map(f => `<div class="frow" data-id="${f.id}">
      <b>${esc(f.name)}</b>
      <small>${esc(srcLabel(f.source))} · ${f.summary.armed_s}s${f.summary.gates_total ? ` · ${f.summary.gates}/${f.summary.gates_total} gates` : ''} · ${Math.round(f.summary.path_m)} m · max ${f.summary.max_speed_mps} m/s${f.summary.crashed ? ' · crashed' : ''}${f.has_video ? ' · video' : ''} · ${fmtTime(f.created)}</small>
      <button class="ghost" data-act="feat">Features</button>
      <button class="ghost" data-act="replay">Replay</button>
      ${f.has_video ? `<button class="ghost" data-act="video">Video</button>` : ''}
      <a href="/api/flights/${f.id}/export.csv">CSV</a>
      ${f.has_video ? `<a href="/api/flights/${f.id}/video" download="flight_${f.id}.webm">WebM</a>` : ''}
      <button class="ghost danger" data-act="del">Delete</button></div>`).join('');
    box.querySelectorAll('.frow').forEach(row => row.addEventListener('click', async e => {
      const act = e.target.dataset.act; if (!act) return;
      const id = row.dataset.id;
      if (act === 'feat') showFeatures(id);
      if (act === 'replay') { await Spatial3DFPV.playReplay(id); showPlayback(id, false); }
      if (act === 'video') { await Spatial3DFPV.playReplay(id); showPlayback(id, true); }
      if (act === 'del') { if (!confirm('Delete this flight and its video?')) return; await api('/flights/' + id, { method: 'DELETE' }).catch(x => alert(x.message)); refresh(); }
    }));
  }
  const srcLabel = s => ({ 'sim-ai': 'AI (sim)', 'sim-manual': 'manual (sim)', 'liftoff-replay': 'Liftoff replay', 'liftoff-telemetry': 'Liftoff telemetry' }[s] || s || 'flight');
  const LABELS = {
    duration_s: 'Duration (s)', airborne_s: 'Airborne (s)', path_m: 'Distance (m)', sample_rate_hz: 'Sample rate (Hz)', resets: 'Respawns',
    crashes: 'Crashes', gates: 'Gates', liftoff_at_s: 'Lift-off at (s)', mean_speed_mps: 'Mean speed (m/s)', p95_speed_mps: 'P95 speed (m/s)',
    impacts: 'Impacts (> 12 g)', peak_impact_g: 'Peak impact (g)', max_speed_mps: 'Max speed (m/s)', max_hspeed_mps: 'Max horizontal (m/s)', max_climb_mps: 'Max climb (m/s)', max_descent_mps: 'Max descent (m/s)',
    mean_alt_m: 'Mean altitude (m)', max_alt_m: 'Max altitude (m)', p95_gload: 'P95 g-load (flight)', max_gload: 'Max g-load (flight)', rolls_total: 'Rolls (turns)',
    flips_total: 'Flips (turns)', yaw_turns_total: 'Yaw turns', inversions: 'Inversions', inverted_pct: 'Time inverted (%)', mean_tilt_deg: 'Mean tilt (°)',
    throttle_mean: 'Throttle mean', throttle_std: 'Throttle std', throttle_activity_per_s: 'Throttle activity /s', time_above_85pct_throttle_pct: 'Time > 85% throttle (%)',
    punch_outs: 'Punch-outs', time_zero_throttle_pct: 'Time at 0 throttle (%)', count: 'Laps', best_s: 'Best lap (s)', mean_s: 'Mean lap (s)',
  };
  const lab = k => LABELS[k] || k.replace(/_/g, ' ').replace(/ dps$/, ' (°/s)').replace(/ per s$/, ' /s').replace(/ pct$/, ' (%)');
  async function showFeatures(id) {
    const box = $('#flightFeatures'); box.innerHTML = '<p class="hint">Computing features…</p>';
    try {
      const [f, m] = await Promise.all([api(`/flights/${id}/features`), api('/flights/' + id)]);
      const groups = Object.entries(f).filter(([k, v]) => v && typeof v === 'object' && !Array.isArray(v));
      const ac = m.axis_check ? `<p class="hint">Axis check (stick vs body rate correlation, healthy &gt; 0.3): roll ${m.axis_check.roll_vs_wx}, pitch ${m.axis_check.pitch_vs_wy}, yaw ${m.axis_check.yaw_vs_minus_wz}.</p>` : '';
      box.innerHTML = `<h3>Features · ${esc(m.name)}</h3>${groups.map(([g, vals]) => `<h4 class="fgrp">${esc(g)}</h4><dl class="facts">${Object.entries(vals).map(([k, v]) => `<div><dt>${esc(lab(k))}</dt><dd>${esc(v ?? '—')}</dd></div>`).join('')}</dl>`).join('')}
        ${ac}<p class="hint">${(f.notes || []).map(esc).join(' ')}</p><div class="row"><a class="ghost btnlink" href="/api/flights/${id}/export.csv">Flight CSV</a>${m.has_raw ? '' : ''}</div>`;
      box.scrollIntoView({ block: 'nearest' });
    } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }
  async function compareFeatures() {
    const box = $('#flightFeatures');
    if (!flights.length) { box.innerHTML = '<p class="hint">No flights to compare.</p>'; return; }
    box.innerHTML = '<p class="hint">Computing features for all flights…</p>';
    const cols = [['flight', 'duration_s'], ['flight', 'airborne_s'], ['flight', 'path_m'], ['motion', 'mean_speed_mps'], ['motion', 'max_speed_mps'], ['motion', 'p95_gload'], ['motion', 'max_gload'], ['motion', 'impacts'],
      ['attitude', 'flips_total'], ['attitude', 'rolls_total'], ['attitude', 'inversions'], ['attitude', 'p95_roll_rate_dps'], ['sticks', 'throttle_mean'], ['sticks', 'punch_outs'],
      ['sticks', 'activity_roll_per_s'], ['sticks', 'activity_pitch_per_s'], ['flight', 'sample_rate_hz']];
    const rows = await Promise.all(flights.map(async fl => { try { return [fl, await api(`/flights/${fl.id}/features`)]; } catch (e) { return [fl, null]; } }));
    box.innerHTML = `<h3>Feature comparison (${rows.length} flights)</h3><div class="tablewrap"><table class="ftable"><thead><tr><th>Flight</th><th>Source</th>${cols.map(([, k]) => `<th>${esc(lab(k))}</th>`).join('')}</tr></thead>
      <tbody>${rows.map(([fl, f]) => `<tr><td>${esc(fl.name)}</td><td>${esc(srcLabel(fl.source))}</td>${cols.map(([g, k]) => `<td>${f && f[g] ? esc(f[g][k] ?? '—') : '—'}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <p class="hint">Liftoff replays are sampled at ~10 Hz, the simulator at 50 Hz: peak g-load and stick activity are not directly comparable across sample rates. Full set of features: <a href="/api/flight-features.csv">CSV</a>.</p>`;
  }

  function showPlayback(id, video) {
    const box = $('#flightPlayback'); box.classList.remove('hidden');
    box.innerHTML = (video ? `<video controls muted style="width:100%;max-width:640px;border-radius:10px;background:#000" src="/api/flights/${id}/video"></video><p class="hint">Recorded video and 3D replay are locked together: play, pause or seek either one.</p>` : '') +
      `<div class="row"><button class="ghost" id="rpPause">Pause / play</button><label class="inl">Speed <select id="rpSpeed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
      <input id="rpSeek" type="range" min="0" max="1" step="0.001" value="0" style="flex:1;min-width:160px"><span id="rpTime" class="hint"></span><button class="ghost" id="rpStop">Back to flying</button></div>`;
    $('#rpPause').onclick = () => Spatial3DFPV.useReplayControl('pause');
    $('#rpSpeed').onchange = e => Spatial3DFPV.useReplayControl('speed', +e.target.value);
    $('#rpSeek').oninput = e => Spatial3DFPV.useReplayControl('seek', +e.target.value);
    $('#rpStop').onclick = () => { Spatial3DFPV.useReplayControl('stop'); box.classList.add('hidden'); box.innerHTML = ''; };
    const v = box.querySelector('video');
    if (v) {                                          // the video drives the replay clock while it plays
      fetch('/api/flights/' + id).then(r => r.json()).then(m => {
        const off = (m.liftoff && m.liftoff.video_offset_s) || 0;
        Spatial3DFPV.attachVideo(v, off);
        v.addEventListener('seeked', () => { if (v.paused) Spatial3DFPV.useReplayControl('seek', Math.min(1, Math.max(0, (v.currentTime + off) / Math.max(1e-6, Spatial3DFPV.replayState().duration)))); });
        v.play().catch(() => { });
      });
    }
    clearInterval(showPlayback.t);
    showPlayback.t = setInterval(() => { const s = Spatial3DFPV.replayState(); if (!s) { clearInterval(showPlayback.t); return; } const sk = $('#rpSeek'); if (sk && document.activeElement !== sk) sk.value = s.frac; const tl = $('#rpTime'); if (tl) tl.textContent = `${s.t.toFixed(1)} / ${s.duration.toFixed(1)} s`; }, 200);
  }

  // ----------------------------------------------------------------- training
  function renderAIFlights() {
    const box = $('#aiFlights'); if (!box) return;
    const checked = new Set([...box.querySelectorAll('input:checked')].map(i => i.value));
    const first = !box.dataset.init; box.dataset.init = '1';
    const usable = flights.filter(f => !String(f.source || '').startsWith('liftoff'));
    const skipped = flights.length - usable.length;
    box.innerHTML = (usable.length ? usable.map(f => {
      const pre = first ? (f.source !== 'sim-ai' && f.summary.gates >= 1) : checked.has(f.id);
      return `<label class="frow chk"><input type="checkbox" value="${f.id}" ${pre ? 'checked' : ''}> <b>${esc(f.name)}</b><small>${f.summary.armed_s}s · ${f.summary.gates}/${f.summary.gates_total} gates · ${f.source === 'sim-ai' ? 'AI' : 'manual'}${f.summary.crashed ? ' · crashed' : ''}</small></label>`;
    }).join('') : '<p class="hint">No simulator flights yet. Training works without them.</p>')
      + (skipped ? `<p class="hint">${skipped} Liftoff flight(s) are not offered here: Liftoff's physics differ from this simulator, so imitating them would teach the wrong vehicle. They are for analysis (Features) and future vision work.</p>` : '');
  }
  async function renderPolicies() {
    const box = $('#aiPolicies'); if (!box) return;
    let list = []; try { list = await api('/policies'); } catch (e) { return; }
    box.innerHTML = list.length ? list.map(p => `<div class="frow" data-id="${p.id}"><b>${esc(p.name)}</b>
      <small>${p.eval ? Math.round(p.eval.success_rate * 100) + '% of held-out courses completed · ' + p.eval.mean_gates.toFixed(2) + '/' + p.eval.gates_total + ' gates · ' + p.eval.mean_speed_mps.toFixed(1) + ' m/s' : ''} · ${(p.env_steps / 1e6).toFixed(1)}M steps${p.imitation_flights ? ' · ' + p.imitation_flights + ' flights imitated' : ''}</small>
      <button class="ghost" data-act="fly">Fly it</button><a href="/api/jobs/${p.id}/files/policy.json?download=true">policy.json</a>
      <button class="ghost" data-act="open">Details</button></div>`).join('') : '<p class="hint">No trained policies yet.</p>';
    box.querySelectorAll('.frow').forEach(row => row.addEventListener('click', async e => {
      const act = e.target.dataset.act; if (!act) return;
      if (act === 'open') Spatial3DApp.openJob(row.dataset.id);
      if (act === 'fly') { await Spatial3DFPV.flyPolicy(row.dataset.id); document.querySelector('.tab[data-view="fly"]').click(); }
    }));
  }
  async function startTraining() {
    $('#aiErr').textContent = '';
    const num = id => parseFloat($('#' + id).value);
    const ids = [...document.querySelectorAll('#aiFlights input:checked')].map(i => i.value);
    const body = {
      name: $('#aiName').value, total_steps: parseInt($('#aiSteps').value), n_gates: num('aiGates'), difficulty_start: num('aiDiff'),
      wind_base: num('aiWind'), wind_sigma: num('aiGust'), obstacles: num('aiObst'), seed: num('aiSeed'),
      flights: ids, bc_epochs: ids.length ? num('aiBC') : 0,
    };
    try {
      const j = await api('/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      Spatial3DApp.openJob(j.id);
    } catch (e) { $('#aiErr').textContent = e.message; }
  }

  // ------------------------------------------------------------ job detail
  async function renderTrainDetail(j) {
    const s = j.summary || {}, ev = s.eval, base = s.baseline_hover;
    const cfg = (j.params.train || {}).config || {};
    const facts = [['Training length', (cfg.total_steps / 1e6).toFixed(1) + 'M env steps'], ['Gates per course', cfg.n_gates], ['Wind', cfg.wind_base + ' m/s + gusts σ ' + cfg.wind_sigma], ['Pylons', cfg.obstacles],
      ['Imitation flights', (j.params.train.flights || []).length + (cfg.bc_epochs ? ` (${cfg.bc_epochs} epochs)` : '')]];
    if (ev) facts.push(['Courses completed', Math.round(ev.success_rate * 100) + '% (' + ev.episodes + ' held-out courses)'], ['Mean gates passed', ev.mean_gates.toFixed(2) + ' / ' + ev.gates_total], ['Crash rate', Math.round(ev.crash_rate * 100) + '%'],
      ['Mean speed', ev.mean_speed_mps.toFixed(1) + ' m/s'], ['Course time', ev.mean_course_time_s ? ev.mean_course_time_s.toFixed(1) + ' s' : '—'], ['Hover-only baseline', base.mean_gates.toFixed(2) + ' gates'], ['Wall time', s.train_seconds + ' s']);
    $('#jdReport').innerHTML = `<h3>Training</h3><dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
      <div class="chartbox"><canvas id="aiChart"></canvas><div class="legend"><span><i style="background:#45d3b0"></i>gates passed (fraction of course, training)</span><span><i style="background:#f0b429"></i>held-out success</span><span><i style="background:#8b98a8"></i>difficulty</span><span><i style="background:#ff6b6b"></i>crash rate</span></div></div>
      ${j.status === 'done' ? '<div class="row"><button class="primary" id="aiFly">Fly this policy in the simulator →</button></div>' : ''}
      <p class="hint">Success is measured on fixed held-out random courses at full difficulty, with the deterministic policy, in the same simulator used for training. It is simulation-to-simulation performance only; nothing here transfers to a real vehicle.</p>`;
    const fly = $('#aiFly'); if (fly) fly.onclick = async () => { await Spatial3DFPV.flyPolicy(j.id); document.querySelector('.tab[data-view="fly"]').click(); };
    drawChart(j);
    if (j.status === 'running') { clearTimeout(renderTrainDetail.t); renderTrainDetail.t = setTimeout(() => { if ($('#aiChart')) drawChart(j); }, 3000); }
  }
  async function drawChart(j) {
    const cv = $('#aiChart'); if (!cv) return;
    let txt = ''; try { const r = await fetch(`/api/jobs/${j.id}/files/progress.csv?download=true`); if (r.ok) txt = await r.text(); } catch (e) { }
    const rows = txt.trim().split('\n').slice(1).map(l => l.split(',').map(Number)).filter(r => r.length >= 10);
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight; cv.width = w * dpr; cv.height = h * dpr;
    const g = cv.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
    const css = getComputedStyle(document.documentElement), line = css.getPropertyValue('--line').trim() || '#2a323d', muted = css.getPropertyValue('--muted').trim() || '#8b98a8';
    g.strokeStyle = line; g.fillStyle = muted; g.font = '11px system-ui'; g.lineWidth = 1;
    const L = 36, R = 8, T = 8, B = 20;
    for (let i = 0; i <= 4; i++) { const y = T + (h - T - B) * i / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke(); g.fillText(((1 - i / 4) * 100) + '%', 2, y + 4); }
    if (rows.length < 2) { g.fillText('Waiting for the first iterations…', L + 10, h / 2); return; }
    const maxS = rows[rows.length - 1][1], X = s => L + (w - L - R) * s / maxS, Y = v => T + (h - T - B) * (1 - Math.max(0, Math.min(1, v)));
    const series = [[4, '#45d3b0', r => r[4] / (j.params.train.config.n_gates || 6)], [8, '#f0b429', r => r[8]], [2, '#8b98a8', r => r[2]], [6, '#ff6b6b', r => r[6]]];
    for (const [, col, f] of series) { g.strokeStyle = col; g.lineWidth = 1.6; g.beginPath(); let started = false; rows.forEach(r => { const v = f(r); if (!Number.isFinite(v)) return; const x = X(r[1]), y = Y(v); started ? g.lineTo(x, y) : g.moveTo(x, y); started = true; }); g.stroke(); }
    g.fillStyle = muted; g.fillText((maxS / 1e6).toFixed(1) + 'M steps', w - 80, h - 4); g.fillText('0', L, h - 4);
  }

  function init() {
    $('#flightRefresh').addEventListener('click', refresh);
    $('#flightCompare').addEventListener('click', compareFeatures);
    $('#aiStart').addEventListener('click', startTraining);
    fetch('/api/config').then(r => r.json()).then(c => { if (!c.rl.torch) { $('#aiNoTorch').classList.remove('hidden'); $('#aiStart').disabled = true; } });
    window.addEventListener('spatial3d:view', e => { if (e.detail === 'fly' || e.detail === 'ai') refresh(); if (e.detail === 'ai') renderPolicies(); if (e.detail === 'fly') Spatial3DFPV.loadPolicies(); });
    refresh();
  }
  window.Spatial3DFlights = { refresh };
  window.Spatial3DAI = { renderTrainDetail };
  init();
})();
