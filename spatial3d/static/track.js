'use strict';
/* Target tracking UI: (1) target picker, (2) live HUD player + analysis charts. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const COLORS = ['#78ff78', '#ffc83c', '#ff8c3c', '#ff5050'];

  // =============================================================== picker
  const P = { file: null, url: null, box: null, boxT: 0, keys: [], view: { x: 0, y: 0, w: 1, h: 1 }, drag: null, pan: null };

  function initPicker() {
    const input = $('#trkFile'), drop = $('#trkDrop'), vid = $('#trkVideo'), cv = $('#trkCanvas');
    drop.addEventListener('click', e => { if (e.target !== input) { e.preventDefault(); input.click(); } });
    input.addEventListener('change', () => setFile(input.files[0]));
    ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
    ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
    drop.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));

    vid.addEventListener('loadedmetadata', () => {
      $('#trkSeek').max = vid.duration; $('#trkSeek').value = 0; vid.currentTime = 0;
      cv.width = Math.min(1280, vid.videoWidth); cv.height = Math.round(cv.width * vid.videoHeight / vid.videoWidth);
      cv.style.aspectRatio = vid.videoWidth + '/' + vid.videoHeight;
      $('#trkPicker').classList.remove('hidden');
      P.view = { x: 0, y: 0, w: 1, h: 1 }; P.box = null; P.keys = []; paint(); updateInfo();
    });
    vid.addEventListener('seeked', () => { const k = P.keys.find(k => Math.abs(k.t - vid.currentTime) < 0.04); P.box = k ? k.box.slice() : null; P.boxT = vid.currentTime; paint(); updateInfo(); });
    vid.addEventListener('error', () => { $('#trkErr').textContent = 'This browser cannot decode the video for preview (try an H.264 MP4).'; });
    $('#trkSeek').addEventListener('input', e => { vid.currentTime = +e.target.value; $('#trkTime').textContent = (+e.target.value).toFixed(2) + ' s'; });
    $('#trkStep').addEventListener('click', e => { const d = +e.target.dataset.d; if (d) { vid.currentTime = Math.max(0, Math.min(vid.duration, vid.currentTime + d)); $('#trkSeek').value = vid.currentTime; $('#trkTime').textContent = vid.currentTime.toFixed(2) + ' s'; } });
    $('#trkResetView').addEventListener('click', () => { P.view = { x: 0, y: 0, w: 1, h: 1 }; paint(); });
    $('#trkClearBox').addEventListener('click', () => { P.keys = P.keys.filter(k => Math.abs(k.t - vid.currentTime) >= 0.04); P.box = null; paint(); updateInfo(); });
    $('#trkBoxInfo').addEventListener('click', e => { const t = e.target.dataset.t; if (t != null) { vid.currentTime = +t; $('#trkSeek').value = +t; $('#trkTime').textContent = (+t).toFixed(2) + ' s'; } });

    const toNorm = e => {
      const r = cv.getBoundingClientRect();
      return [P.view.x + (e.clientX - r.left) / r.width * P.view.w, P.view.y + (e.clientY - r.top) / r.height * P.view.h];
    };
    cv.addEventListener('pointerdown', e => {
      try { cv.setPointerCapture(e.pointerId); } catch (err) { /* synthetic/unsupported pointer */ }
      if (e.shiftKey || e.button === 1 || e.button === 2) P.pan = { x: e.clientX, y: e.clientY };
      else { const [x, y] = toNorm(e); P.drag = { x0: x, y0: y }; P.box = [x, y, 0, 0]; P.boxT = vid.currentTime; }
    });
    cv.addEventListener('pointermove', e => {
      if (P.pan) {
        const r = cv.getBoundingClientRect();
        P.view.x -= (e.clientX - P.pan.x) / r.width * P.view.w; P.view.y -= (e.clientY - P.pan.y) / r.height * P.view.h;
        P.pan = { x: e.clientX, y: e.clientY }; clampView(); paint();
      } else if (P.drag) {
        const [x, y] = toNorm(e);
        P.box = [Math.min(x, P.drag.x0), Math.min(y, P.drag.y0), Math.abs(x - P.drag.x0), Math.abs(y - P.drag.y0)]; paint();
      }
    });
    cv.addEventListener('pointerup', () => {
      const wasDrag = !!P.drag; P.drag = null; P.pan = null;
      if (P.box && (P.box[2] < 0.002 || P.box[3] < 0.002)) P.box = null;
      if (wasDrag && P.box) { P.keys = P.keys.filter(k => Math.abs(k.t - P.boxT) >= 0.04); P.keys.push({ t: P.boxT, box: P.box.slice() }); P.keys.sort((a, b) => a.t - b.t); }
      paint(); updateInfo();
    });
    cv.addEventListener('contextmenu', e => e.preventDefault());
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const [nx, ny] = toNorm(e), z = Math.exp(e.deltaY * 0.0015), v = P.view;
      const nw = Math.max(0.01, Math.min(1, v.w * z)), nh = Math.max(0.01, Math.min(1, v.h * z));
      v.x = nx - (nx - v.x) * nw / v.w; v.y = ny - (ny - v.y) * nh / v.h; v.w = nw; v.h = nh; clampView(); paint();
    }, { passive: false });
    $('#trkStart').addEventListener('click', submit);
    ['trkSize', 'trkFov'].forEach(id => $('#' + id).addEventListener('input', updateInfo));
  }

  function clampView() { const v = P.view; v.x = Math.max(0, Math.min(1 - v.w, v.x)); v.y = Math.max(0, Math.min(1 - v.h, v.y)); }

  function setFile(f) {
    if (!f) return;
    if (!/\.(mp4|mov|mkv|avi|webm|m4v)$/i.test(f.name)) { $('#trkErr').textContent = 'Unsupported file type.'; return; }
    $('#trkErr').textContent = '';
    if (P.url) URL.revokeObjectURL(P.url);
    P.file = f; P.url = URL.createObjectURL(f); $('#trkVideo').src = P.url;
    $('#trkDrop').classList.add('has'); $('#trkDropTitle').textContent = f.name;
    $('#trkDropSub').textContent = (f.size / 1048576).toFixed(1) + ' MB · click to change';
  }

  function paint() {
    const vid = $('#trkVideo'), cv = $('#trkCanvas'), ctx = cv.getContext('2d');
    if (!vid.videoWidth) return;
    const v = P.view, W = vid.videoWidth, H = vid.videoHeight;
    ctx.imageSmoothingEnabled = v.w > 0.4;
    ctx.drawImage(vid, v.x * W, v.y * H, v.w * W, v.h * H, 0, 0, cv.width, cv.height);
    if (P.box) {
      const b = P.box, sx = cv.width / v.w, sy = cv.height / v.h;
      const x = (b[0] - v.x) * sx, y = (b[1] - v.y) * sy, w = b[2] * sx, h = b[3] * sy;
      ctx.lineWidth = 2; ctx.strokeStyle = '#45d3b0'; ctx.strokeRect(x, y, w, h);
      ctx.strokeStyle = 'rgba(0,0,0,.6)'; ctx.lineWidth = 1; ctx.strokeRect(x - 1.5, y - 1.5, w + 3, h + 3);
    }
    $('#trkZoom').textContent = (1 / P.view.w).toFixed(1) + '×';
    $('#trkKeyCount').textContent = P.keys.length ? P.keys.length + ' box' + (P.keys.length > 1 ? 'es' : '') : '';
  }

  function updateInfo() {
    const ok = P.file && P.keys.length > 0;
    $('#trkStart').disabled = !ok;
    const vid = $('#trkVideo');
    $('#trkBoxInfo').innerHTML = ok
      ? `Target marked at ${P.keys.map((k, i) => `<a href="javascript:void 0" data-t="${k.t}">${k.t.toFixed(2)} s</a> (${(k.box[2] * vid.videoWidth).toFixed(0)}×${(k.box[3] * vid.videoHeight).toFixed(0)} px)${i === 0 ? ' = start' : ''}`).join(' · ')}. `
        + 'Tracking starts at the first box; later boxes re-seed the tracker there (use them after cuts, zooms or where it lost the target). Clear box removes the box at the current time.'
      : 'Scrub to a frame where the target is visible, then drag a tight box around it. You can add more boxes at other times as keyframes.';
    const size = +$('#trkSize').value;
    $('#trkSizeNote').textContent = size > 0 ? '' : 'Without a size, range / speed / closing rate are unavailable; time-to-contact and bearing still work.';
  }

  function submit() {
    const fd = new FormData(), first = P.keys[0], b = first.box, vid = $('#trkVideo');
    fd.append('video', P.file);
    fd.append('box_x', b[0]); fd.append('box_y', b[1]); fd.append('box_w', b[2]); fd.append('box_h', b[3]);
    fd.append('t0', Math.max(0, first.t));
    fd.append('keyframes', JSON.stringify(P.keys.slice(1).map(k => [k.t, ...k.box])));
    fd.append('pred_model', $('#trkModel').value); fd.append('t1', +$('#trkEnd').value || 0);
    fd.append('size_m', +$('#trkSize').value || 0); fd.append('hfov_deg', +$('#trkFov').value || 82);
    fd.append('horizon_s', +$('#trkHorizon').value || 3); fd.append('crop', $('#trkCrop').value);
    fd.append('render', $('#trkRender').checked ? 'true' : 'false'); fd.append('name', $('#trkName').value);
    $('#trkStart').disabled = true; $('#trkErr').textContent = '';
    const bar = $('#trkBar'); bar.classList.remove('hidden');
    const xhr = new XMLHttpRequest(); xhr.open('POST', '/api/track');
    xhr.upload.onprogress = e => { if (e.lengthComputable) { const p = Math.round(100 * e.loaded / e.total); $('i', bar).style.width = p + '%'; $('span', bar).textContent = 'Uploading ' + p + '%'; } };
    xhr.onload = () => {
      bar.classList.add('hidden'); updateInfo();
      let body = {}; try { body = JSON.parse(xhr.responseText); } catch (e) { }
      if (xhr.status >= 200 && xhr.status < 300) window.Spatial3DApp.openJob(body.id);
      else $('#trkErr').textContent = body.detail || ('Upload failed (' + xhr.status + ')');
    };
    xhr.onerror = () => { bar.classList.add('hidden'); updateInfo(); $('#trkErr').textContent = 'Network error while uploading.'; };
    xhr.send(fd);
  }

  // =============================================================== player
  const fmt = (v, nd = 0, unit = '', plus = false) => v == null ? '--' : (plus && v >= 0 ? '+' : '') + v.toFixed(nd) + unit;

  function lowerBound(arr, t) { let lo = 0, hi = arr.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (arr[m] <= t) lo = m; else hi = m - 1; } return lo; }

  function drawHud(ctx, W, H, T, i) {
    const c = T.cols, m = T.meta, sc = Math.max(0.6, Math.min(W, H) / 720), st = c.state[i], col = COLORS[st];
    const cx = c.x[i] * W, cy = c.y[i] * H, bw = Math.max(10, c.w[i] * W), bh = Math.max(10, c.h[i] * H);
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    // trail
    ctx.strokeStyle = 'rgba(255,170,60,.9)'; ctx.lineWidth = 2 * sc; ctx.beginPath();
    for (let j = Math.max(0, i - 60); j <= i; j++) { const x = c.x[j] * W, y = c.y[j] * H; j === Math.max(0, i - 60) ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
    // prediction
    ctx.strokeStyle = 'rgba(170,120,255,.95)'; ctx.fillStyle = 'rgba(170,120,255,.95)'; ctx.beginPath(); ctx.moveTo(cx, cy);
    T.pred.forEach(p => ctx.lineTo(p.x[i] * W, p.y[i] * H)); ctx.stroke();
    ctx.font = `${12 * sc}px ui-monospace,Consolas,monospace`;
    T.pred.forEach(p => {                                // calibrated 95 % uncertainty ellipses
      const cv = p.cov && p.cov[i]; if (!cv) return;
      const a = cv[0] * W * W, b = cv[1] * W * H, d = cv[2] * H * H, tr = (a + d) / 2, det = Math.sqrt(Math.max(0, (a - d) * (a - d) / 4 + b * b));
      const l1 = tr + det, l2 = Math.max(0, tr - det), ang = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b), k95 = 2.4477;
      ctx.save(); ctx.strokeStyle = 'rgba(170,120,255,.55)'; ctx.lineWidth = 1.2 * sc; ctx.setLineDash([4 * sc, 4 * sc]);
      ctx.beginPath(); ctx.ellipse(p.x[i] * W, p.y[i] * H, Math.max(2, k95 * Math.sqrt(l1)), Math.max(2, k95 * Math.sqrt(l2)), ang, 0, 6.3); ctx.stroke(); ctx.restore();
    });
    T.pred.forEach((p, k) => {
      const x = p.x[i] * W, y = p.y[i] * H;
      ctx.beginPath(); ctx.arc(x, y, 4.5 * sc, 0, 6.3); ctx.fill();
      ctx.fillStyle = '#e0d0ff'; ctx.fillText('+' + m.taus[k] + 's', x + 8 * sc, y - 6 * sc); ctx.fillStyle = 'rgba(170,120,255,.95)';
    });
    if (c.key && c.key[i]) { ctx.fillStyle = '#45d3b0'; ctx.font = `${12 * sc}px ui-monospace,Consolas,monospace`; ctx.fillText('KEYFRAME', cx - 30 * sc, cy - bh / 2 - 12 * sc); }
    // brackets
    const x0 = cx - bw / 2 - 4 * sc, y0 = cy - bh / 2 - 4 * sc, x1 = cx + bw / 2 + 4 * sc, y1 = cy + bh / 2 + 4 * sc, L = Math.max(6, Math.min(x1 - x0, y1 - y0) * 0.3);
    ctx.strokeStyle = col; ctx.lineWidth = 2.2 * sc;
    [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]].forEach(([x, y, dx, dy]) => { ctx.beginPath(); ctx.moveTo(x + dx * L, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * L); ctx.stroke(); });
    // telemetry
    const rows = [['TARGET', '']];
    if (m.size_m > 0) rows.push(['RNG', fmt(c.rng[i], 0, ' m')], ['SPD', fmt(c.spd[i], 1, ' m/s')], ['V/S', fmt(c.vs[i], 1, ' m/s', true)], ['CLS', fmt(c.cls[i], 1, ' m/s', true)]);
    rows.push(['TTC', c.ttc[i] == null || c.ttc[i] > 99 ? '--' : c.ttc[i].toFixed(1) + ' s']);
    const px = Math.min(W - 190 * sc, Math.max(4, x1 + 10 * sc)), py = Math.max(22 * sc, Math.min(H - rows.length * 20 * sc - 6, y0));
    ctx.fillStyle = 'rgba(0,0,0,.5)'; ctx.fillRect(px - 6, py - 16 * sc, 182 * sc, rows.length * 20 * sc + 6);
    ctx.font = `${13 * sc}px ui-monospace,Consolas,monospace`;
    rows.forEach(([a, b], k) => { ctx.fillStyle = col; ctx.fillText(a, px, py + k * 20 * sc); ctx.fillStyle = '#ececec'; ctx.fillText(b, px + 58 * sc, py + k * 20 * sc); });
    // lock bar
    const bx = 14 * sc, by = H - 30 * sc, bwid = 210 * sc;
    ctx.fillStyle = 'rgba(0,0,0,.45)'; ctx.fillRect(bx - 4, by - 22 * sc, bwid + 8, 36 * sc);
    ctx.fillStyle = '#444'; ctx.fillRect(bx, by, bwid, 9 * sc); ctx.fillStyle = col; ctx.fillRect(bx, by, bwid * c.conf[i], 9 * sc);
    ctx.font = `${12 * sc}px ui-monospace,Consolas,monospace`; ctx.fillText(`${m.states[st]}  CONF ${Math.round(c.conf[i] * 100)}%`, bx, by - 6 * sc);
  }

  function drawCharts(cv, T, t) {
    const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    const ctx = cv.getContext('2d'), W = cv.width, H = cv.height, c = T.cols, ts = c.t;
    const t0 = ts[0], t1 = ts[ts.length - 1], hasR = T.meta.size_m > 0;
    const plots = hasR ? [['Range (m)', c.rng_s, '#6cb6ff'], ['Closing rate (m/s)', c.cls_s, '#ffb454'], ['Time to contact (s)', c.ttc_s.map(v => v == null || v > 60 || v < 0 ? null : v), '#c9a0ff'], ['Lock confidence', c.conf, '#78ff78']]
      : [['Time to contact (s)', c.ttc_s.map(v => v == null || v > 60 || v < 0 ? null : v), '#c9a0ff'], ['Lock confidence', c.conf, '#78ff78']];
    const ph = H / plots.length, X = tt => (tt - t0) / (t1 - t0 || 1) * (W - 70 * dpr) + 60 * dpr;
    ctx.font = `${11 * dpr}px system-ui`;
    plots.forEach(([label, arr, color], k) => {
      const y0 = k * ph + 14 * dpr, y1 = (k + 1) * ph - 6 * dpr;
      const vals = arr.filter(v => v != null); if (!vals.length) { ctx.fillStyle = '#888'; ctx.fillText(label + ': n/a', 6 * dpr, y0 + 10 * dpr); return; }
      let lo = Math.min(...vals), hi = Math.max(...vals); if (hi - lo < 1e-6) { hi += 1; lo -= 1; } const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      const Y = v => y1 - (v - lo) / (hi - lo) * (y1 - y0);
      ctx.strokeStyle = 'rgba(128,128,128,.25)'; ctx.lineWidth = 1; ctx.strokeRect(60 * dpr, y0, W - 70 * dpr, y1 - y0);
      // lost / coasting shading
      ctx.fillStyle = 'rgba(255,80,80,.15)';
      for (let i = 0; i < ts.length; i++) if (c.state[i] >= 2) ctx.fillRect(X(ts[i]), y0, Math.max(1, X(ts[Math.min(ts.length - 1, i + 1)]) - X(ts[i])), y1 - y0);
      ctx.strokeStyle = color; ctx.lineWidth = 1.6 * dpr; ctx.beginPath(); let pen = false;
      arr.forEach((v, i) => { if (v == null) { pen = false; return; } const x = X(ts[i]), y = Y(v); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; }); ctx.stroke();
      ctx.fillStyle = getComputedStyle(document.body).color; ctx.globalAlpha = .75; ctx.fillText(label, 6 * dpr, y0 + 10 * dpr);
      ctx.fillText(hi.toFixed(hi > 20 ? 0 : 1), 6 * dpr, y0 + 24 * dpr); ctx.fillText(lo.toFixed(lo > 20 ? 0 : 1), 6 * dpr, y1); ctx.globalAlpha = 1;
    });
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.moveTo(X(t), 0); ctx.lineTo(X(t), H); ctx.stroke();
  }

  function drawRadar(cv, T, i) {
    const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    const g = cv.getContext('2d'), W = cv.width, H = cv.height, c = T.cols;
    const xs = c.rx_s, zs = c.rz_s;
    g.clearRect(0, 0, W, H);
    if (!xs || xs[i] == null) return;
    let maxZ = 10;
    for (let j = Math.max(0, i - 300); j <= i; j++) if (zs[j] != null) maxZ = Math.max(maxZ, zs[j] * 1.15, Math.abs(xs[j]) * 1.6);
    T.pred.forEach(p => { if (p.rz && p.rz[i] != null) maxZ = Math.max(maxZ, p.rz[i] * 1.1, Math.abs(p.rx[i]) * 1.6); });
    const s = (H - 24 * dpr) / maxZ, X = x => W / 2 + x * s, Y = z => H - 12 * dpr - z * s;
    g.font = `${10 * dpr}px system-ui`; g.fillStyle = 'rgba(128,128,128,.85)'; g.strokeStyle = 'rgba(128,128,128,.25)'; g.lineWidth = dpr;
    const step = maxZ > 200 ? 50 : maxZ > 80 ? 20 : maxZ > 30 ? 10 : 5;
    for (let z = step; z < maxZ; z += step) { g.beginPath(); g.arc(W / 2, Y(0), z * s, Math.PI, 2 * Math.PI); g.stroke(); g.fillText(z + ' m', W / 2 + 3, Y(z) + 10 * dpr); }
    g.strokeStyle = 'rgba(255,170,60,.9)'; g.lineWidth = 2 * dpr; g.beginPath(); let pen = false;
    for (let j = Math.max(0, i - 300); j <= i; j++) { if (xs[j] == null) { pen = false; continue; } if (pen) g.lineTo(X(xs[j]), Y(zs[j])); else g.moveTo(X(xs[j]), Y(zs[j])); pen = true; }
    g.stroke();
    g.strokeStyle = 'rgba(170,120,255,.95)'; g.fillStyle = 'rgba(170,120,255,.95)'; g.beginPath(); g.moveTo(X(xs[i]), Y(zs[i]));
    T.pred.forEach(p => { if (p.rz && p.rz[i] != null) g.lineTo(X(p.rx[i]), Y(p.rz[i])); });
    g.stroke();
    T.pred.forEach((p, k) => { if (p.rz && p.rz[i] != null) { g.beginPath(); g.arc(X(p.rx[i]), Y(p.rz[i]), 3.5 * dpr, 0, 6.3); g.fill(); g.fillText('+' + T.meta.taus[k] + 's', X(p.rx[i]) + 6 * dpr, Y(p.rz[i])); } });
    g.fillStyle = '#78ff78'; g.beginPath(); g.arc(X(xs[i]), Y(zs[i]), 5 * dpr, 0, 6.3); g.fill();
    g.fillStyle = '#ececec'; g.beginPath(); g.moveTo(W / 2, Y(0) - 8 * dpr); g.lineTo(W / 2 - 6 * dpr, Y(0)); g.lineTo(W / 2 + 6 * dpr, Y(0)); g.fill();
  }

  function mountPlayer(host, jobId, T, hasAnnotated) {
    const ar = T.meta.video_w / T.meta.video_h;
    host.innerHTML = `
      <div class="hudwrap" style="--ar:${ar}">
        <video controls muted playsinline preload="auto" src="/api/jobs/${jobId}/source"></video>
        <canvas class="hud"></canvas>
      </div>
      ${T.meta.size_m > 0 ? '<div class="radarwrap"><canvas class="radar"></canvas><p class="hint">Top-down view of the target relative to the camera (camera at the bottom centre, looking up): past track orange, now green, predicted +1/+2/+3 s purple. Metres.</p></div>' : ''}
      <canvas class="charts" title="Click to seek"></canvas>
      <p class="hint">${esc(T.meta.note)} Prediction: ${T.summary.pred_model === 'ca' ? 'constant acceleration (capped)' : 'constant velocity'} in the camera-motion-compensated frame, i.e. it assumes the camera keeps its current view. Dashed ellipses are 95 % regions calibrated on this clip's own back-test.</p>`;
    const vid = $('video', host), ov = $('canvas.hud', host), ch = $('canvas.charts', host), rd = $('canvas.radar', host);
    vid.addEventListener('error', () => {
      // The browser cannot decode the original codec (e.g. MPEG-4 Part 2, HEVC). Fall back if possible.
      if (hasAnnotated && !vid.dataset.fallback) {
        vid.dataset.fallback = '1'; ov.style.display = 'none';
        vid.src = `/api/jobs/${jobId}/files/annotated.mp4`;
        host.insertAdjacentHTML('afterbegin', '<p class="hint">Your browser cannot play the original codec, so the pre-rendered annotated video is shown (HUD burned in).</p>');
      } else if (!vid.dataset.fallback) {
        vid.dataset.fallback = '1';
        host.insertAdjacentHTML('afterbegin', '<p class="err">Your browser cannot decode this video codec, so the live HUD cannot be shown. Re-run with "Also render annotated MP4", or convert the clip to H.264. The charts and exports below are still valid.</p>');
      }
    });
    const ts = T.cols.t;
    let raf = 0;
    const render = () => {
      raf = 0;
      const t = vid.currentTime, r = ov.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
      const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
      if (ov.width !== W || ov.height !== H) { ov.width = W; ov.height = H; }
      const ctx = ov.getContext('2d'); ctx.clearRect(0, 0, W, H);
      if (t >= ts[0] - 0.05 && t <= ts[ts.length - 1] + 0.1) drawHud(ctx, W, H, T, lowerBound(ts, t));
      drawCharts(ch, T, Math.min(Math.max(t, ts[0]), ts[ts.length - 1]));
      if (rd) drawRadar(rd, T, lowerBound(ts, Math.min(Math.max(t, ts[0]), ts[ts.length - 1])));
    };
    const kick = () => { if (!raf) raf = requestAnimationFrame(render); };
    ['timeupdate', 'seeked', 'play', 'pause', 'loadeddata', 'resize'].forEach(e => vid.addEventListener(e, kick));
    if (vid.requestVideoFrameCallback) { const loop = () => { kick(); vid.requestVideoFrameCallback(loop); }; vid.requestVideoFrameCallback(loop); }
    else { const loop = () => { kick(); if (!vid.paused) requestAnimationFrame(loop); }; vid.addEventListener('play', loop); }
    ch.addEventListener('click', e => { const r = ch.getBoundingClientRect(), f = (e.clientX - r.left - 60) / (r.width - 70); vid.currentTime = ts[0] + Math.min(1, Math.max(0, f)) * (ts[ts.length - 1] - ts[0]); });
    window.addEventListener('resize', kick);
    vid.currentTime = ts[0]; kick();
  }

  async function renderTrackDetail(j) {
    const host = $('#jdViewer'); if (!host) return;
    const s = j.summary || {};
    if (!j.artifacts.some(a => a.path === 'track.json')) { host.innerHTML = ''; return; }
    host.innerHTML = '<h3>Tracking result</h3><div id="trkPlayer"></div>';
    try {
      const T = await (await fetch(`/api/jobs/${j.id}/files/track.json`)).json();
      const sm = T.summary, hasR = T.meta.size_m > 0;
      const facts = [['Frames tracked', sm.frames], ['Duration', sm.duration_s + ' s'], ['Locked (high confidence)', sm.locked_pct + '%'], ['Degraded', sm.degraded_pct + '%'], ['Coasting / lost', sm.coast_lost_pct + '%'], ['Lost events', sm.lost_events],
        ['Mean confidence', Math.round(sm.mean_confidence * 100) + '%'], ['Ego-motion inliers', sm.ego_inliers_median], ['Keyframes used', sm.keyframes_used || 0],
        ['Headline numbers from', (sm.headline_frames_pct != null ? sm.headline_frames_pct + '% of frames' : '—') + ' (locked/degraded only)'],
        ['Range', hasR && sm.min_range_m != null ? sm.min_range_m + ' – ' + sm.max_range_m + ' m' : hasR ? 'n/a (no measured frames)' : 'n/a (no target size)'],
        ['Peak closing rate', hasR && sm.peak_closing_mps != null ? sm.peak_closing_mps + ' m/s' : 'n/a'], ['Min time-to-contact', sm.min_ttc_s != null ? sm.min_ttc_s + ' s' : 'n/a']];
      const qcls = sm.quality === 'good' ? '' : sm.quality === 'partial' ? 'warn' : 'bad';
      const bt = sm.prediction;
      let btHtml = '';
      if (bt && bt.n && bt.n.some(n => n > 0)) {
        const m = bt.models, cell = (arr, k) => arr[k] == null ? '—' : arr[k];
        const cov = bt.coverage_pct || [];
        btHtml = `<h3>Prediction consistency check (not ground truth)</h3>
          <p class="hint">For every locked frame the app extrapolated the target from what it knew at that moment and compared that with <b>this tracker's own smoothed track</b> +1/+2/+3 s later. It shows whether the forecasts are self-consistent; it cannot reveal a track that followed the wrong object. Only ${cov.length ? cov.map((c, k) => `+${bt.taus[k]} s: ${c}%`).join(', ') : '—'} of the frames could be scored (both ends locked). Errors are in multiples of the target's own size and in analysis pixels (${T.meta.work[0]} px wide). “Stays put” is the do-nothing baseline. For real accuracy, compare against hand-marked positions (keyframes you didn't use).</p>
          <div class="tablewrap"><table class="ftable"><thead><tr><th>Horizon</th><th>Samples</th><th>Constant velocity</th><th>Constant accel.</th><th>Stays put</th><th>CV error px (median / p90)</th><th>Inside raw 95 % ellipse</th></tr></thead><tbody>
          ${bt.taus.map((tau, k) => `<tr><td>+${tau} s</td><td>${bt.n[k]}</td><td>${cell(m.cv.median_target_sizes, k)}×</td><td>${cell(m.ca.median_target_sizes, k)}×</td><td>${cell(m.static.median_target_sizes, k)}×</td><td>${cell(m.cv.median_px, k)} / ${cell(m.cv.p90_px, k)}</td><td>${bt.coverage95_cv[k] == null ? '—' : bt.coverage95_cv[k] + ' %'}</td></tr>`).join('')}
          </tbody></table></div>
          <p class="hint">Most consistent model at +1 s on this clip: <b>${esc(bt.best_at_1s || '—')}</b>. The HUD ellipses are rescaled so that 95 % of these outcomes fall inside them. With few scored frames (lost lock, short clips) these numbers are not reliable.</p>`;
      }
      $('#jdReport').innerHTML = `<h3>Tracking summary</h3><div class="verdict ${qcls}"><b>Tracking quality: ${esc(sm.quality)}</b><br>${esc(sm.quality_note)}</div><dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>${btHtml}`;
      mountPlayer($('#trkPlayer'), j.id, T, j.artifacts.some(a => a.path === 'annotated.mp4'));
    } catch (e) { host.insertAdjacentHTML('beforeend', `<p class="err">Could not load tracking data: ${esc(e.message)}</p>`); }
  }

  window.Spatial3DTrack = { initPicker, renderTrackDetail };
})();
