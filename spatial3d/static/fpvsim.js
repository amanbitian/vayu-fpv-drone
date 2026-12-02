'use strict';
/* Browser FPV simulator: rate-mode quad (fpvcore.js), software 3D camera, keyboard/gamepad/RC input,
   flight recorder (video feed + sticks + state + environment) and an optional AI autopilot. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;
  const F = window.FPVCore;
  const W = 640, H = 360;

  const S = {
    ready: false, visible: false, spec: null, track: null, quad: F.makeQuad(), armed: false, ended: null, gate: 0,
    flightT: 0, gust: [0, 0, 0], windBase: [0, 0, 0], prevAct: [0, 0, 0, -1], sticks: [0, 0, 0, -1], act: [0, 0, 0, -1],
    acc: 0, last: 0, cam: 'fpv', mode: 'angle', policy: null, policyId: '', ai: false, rec: null, events: [], replay: null,
    keys: new Set(), thrInt: -1, kb: [0, 0, 0], pilot: 'keyboard', maxSpeed: 0, pathLen: 0, endTimer: 0, raf: 0,
    map: null,
  };

  // ------------------------------------------------------------------ settings
  const MAPS = {
    standard: { roll: [2, false], pitch: [3, true], yaw: [0, false], thr: [1, true], integrate: true },
    aetr: { roll: [0, false], pitch: [1, true], yaw: [3, false], thr: [2, false], integrate: false },
    taer: { roll: [1, false], pitch: [2, true], yaw: [3, false], thr: [0, false], integrate: false },
  };
  function loadMap() { try { return JSON.parse(localStorage.getItem('fpvMap')) || JSON.parse(JSON.stringify(MAPS.standard)); } catch (e) { return JSON.parse(JSON.stringify(MAPS.standard)); } }
  function saveMap() { try { localStorage.setItem('fpvMap', JSON.stringify(S.map)); } catch (e) { } }
  S.map = loadMap();

  // ---------------------------------------------------------------------- 3D
  const cam = { pos: [0, 0, 0], fwd: [1, 0, 0], right: [0, -1, 0], up: [0, 0, 1], f: 300 };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const mulR = (R, b) => [R[0] * b[0] + R[1] * b[1] + R[2] * b[2], R[3] * b[0] + R[4] * b[1] + R[5] * b[2], R[6] * b[0] + R[7] * b[1] + R[8] * b[2]];

  function updateCamera() {
    const q = S.quad, R = F.rot(q.q), sp = S.spec;
    cam.f = (W / 2) / Math.tan(sp.cam.hfov_deg * Math.PI / 360);
    if (S.cam === 'fpv') {
      const t = sp.cam.tilt_deg * Math.PI / 180, o = mulR(R, sp.cam.offset);
      cam.pos = [q.p[0] + o[0], q.p[1] + o[1], q.p[2] + o[2]];
      cam.fwd = mulR(R, [Math.cos(t), 0, Math.sin(t)]);
      cam.up = mulR(R, [-Math.sin(t), 0, Math.cos(t)]);
      const l = mulR(R, [0, 1, 0]); cam.right = [-l[0], -l[1], -l[2]];
    } else {
      const yaw = F.yawOf(q.q);
      cam.pos = [q.p[0] - Math.cos(yaw) * 3.4, q.p[1] - Math.sin(yaw) * 3.4, q.p[2] + 1.3];
      cam.fwd = norm(sub([q.p[0], q.p[1], q.p[2] + 0.25], cam.pos));
      cam.right = norm(cross(cam.fwd, [0, 0, 1]));
      cam.up = cross(cam.right, cam.fwd);
      cam.f = (W / 2) / Math.tan(35 * Math.PI / 180);
    }
  }
  const toCam = p => { const d = sub(p, cam.pos); return [dot(d, cam.right), dot(d, cam.up), dot(d, cam.fwd)]; };
  const scr = c => [W / 2 + cam.f * c[0] / c[2], H / 2 - cam.f * c[1] / c[2]];
  const NEAR = 0.15;

  function clipPoly(pts) {          // camera-space polygon vs near plane
    const out = [];
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length], ain = a[2] >= NEAR, bin = b[2] >= NEAR;
      if (ain) out.push(a);
      if (ain !== bin) { const t = (NEAR - a[2]) / (b[2] - a[2]); out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, NEAR]); }
    }
    return out;
  }
  function poly(ctx, world, fill, stroke, lw) {
    const c = clipPoly(world.map(toCam)); if (c.length < 3) return;
    ctx.beginPath();
    c.forEach((p, i) => { const s = scr(p); i ? ctx.lineTo(s[0], s[1]) : ctx.moveTo(s[0], s[1]); });
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
  }
  function line(ctx, a, b, color, lw) {
    let p = toCam(a), q = toCam(b);
    if (p[2] < NEAR && q[2] < NEAR) return;
    if (p[2] < NEAR) { const t = (NEAR - p[2]) / (q[2] - p[2]); p = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, NEAR]; }
    if (q[2] < NEAR) { const t = (NEAR - q[2]) / (p[2] - q[2]); q = [q[0] + (p[0] - q[0]) * t, q[1] + (p[1] - q[1]) * t, NEAR]; }
    const s = scr(p), e = scr(q);
    ctx.strokeStyle = color; ctx.lineWidth = lw || 1; ctx.beginPath(); ctx.moveTo(s[0], s[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
  }

  function gateGeom(g, r) {
    const n = g.normal, u = norm(cross([0, 0, 1], n)), v = cross(n, u), N = 20, ring = [];
    for (let k = 0; k < N; k++) {
      const a0 = k / N * Math.PI * 2, a1 = (k + 1) / N * Math.PI * 2, R0 = r, R1 = r + 0.2;
      const P = (a, R) => [g.pos[0] + (u[0] * Math.cos(a) + v[0] * Math.sin(a)) * R, g.pos[1] + (u[1] * Math.cos(a) + v[1] * Math.sin(a)) * R, g.pos[2] + (u[2] * Math.cos(a) + v[2] * Math.sin(a)) * R];
      ring.push([P(a0, R0), P(a0, R1), P(a1, R1), P(a1, R0)]);
    }
    return { ring, u };
  }

  function render() {
    const cv = $('#fpvCam'), ctx = cv.getContext('2d');
    updateCamera();
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#5b8fd1'); sky.addColorStop(1, '#bcd6ea');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, H);
    // ground
    const cx = cam.pos[0], cy = cam.pos[1], B = 4000;
    poly(ctx, [[cx - B, cy - B, 0], [cx + B, cy - B, 0], [cx + B, cy + B, 0], [cx - B, cy + B, 0]], '#4d6a45');
    // grid
    const cell = 2, span = 36, gx0 = Math.floor((cx - span) / cell) * cell, gy0 = Math.floor((cy - span) / cell) * cell;
    for (let x = gx0; x <= cx + span; x += cell) { const d = Math.abs(x - cx); line(ctx, [x, cy - span, 0], [x, cy + span, 0], `rgba(255,255,255,${(0.2 * (1 - d / span)).toFixed(3)})`, 1); }
    for (let y = gy0; y <= cy + span; y += cell) { const d = Math.abs(y - cy); line(ctx, [cx - span, y, 0], [cx + span, y, 0], `rgba(255,255,255,${(0.2 * (1 - d / span)).toFixed(3)})`, 1); }
    const tr = S.track;
    if (!tr) return;
    // start pad
    const sp = tr.start.pos, pad = 1.2;
    poly(ctx, [[sp[0] - pad, sp[1] - pad, 0.01], [sp[0] + pad, sp[1] - pad, 0.01], [sp[0] + pad, sp[1] + pad, 0.01], [sp[0] - pad, sp[1] + pad, 0.01]], '#8c9aa6', '#e8edf1', 2);
    // replay: flown path
    if (S.replay && S.replay.path) {
      const P = S.replay.path;
      for (let i = 1; i < P.length; i++) if (P[i] && P[i - 1]) line(ctx, P[i - 1], P[i], 'rgba(255,200,60,0.85)', 2);
    }
    // objects sorted far -> near
    const objs = [];
    tr.gates.forEach((g, i) => objs.push({ d: Math.hypot(g.pos[0] - cam.pos[0], g.pos[1] - cam.pos[1], g.pos[2] - cam.pos[2]), kind: 'gate', i }));
    tr.obstacles.forEach((b, i) => objs.push({ d: Math.hypot((b.min[0] + b.max[0]) / 2 - cam.pos[0], (b.min[1] + b.max[1]) / 2 - cam.pos[1], 0), kind: 'box', i }));
    objs.sort((a, b) => b.d - a.d);
    for (const o of objs) {
      if (o.kind === 'gate') {
        const g = tr.gates[o.i], geo = gateGeom(g, tr.radius);
        const state = o.i < S.gate ? 0 : o.i === S.gate ? 1 : 2;
        const col = state === 0 ? '#2f8f5b' : state === 1 ? '#ffa31a' : '#4f9dff';
        // post
        const hw = 0.05, bz = g.pos[2] - tr.radius - 0.2, u = geo.u;
        poly(ctx, [[g.pos[0] - u[0] * hw, g.pos[1] - u[1] * hw, 0], [g.pos[0] + u[0] * hw, g.pos[1] + u[1] * hw, 0], [g.pos[0] + u[0] * hw, g.pos[1] + u[1] * hw, bz], [g.pos[0] - u[0] * hw, g.pos[1] - u[1] * hw, bz]], '#555e66');
        if (state === 1) for (const q of geo.ring) poly(ctx, q.map(p => [p[0] + (p[0] - g.pos[0]) * 0.0, p[1], p[2]]), 'rgba(255,170,30,0.35)', col, 3);
        for (const q of geo.ring) poly(ctx, q, col, state === 1 ? '#fff4d6' : null, 1);
      } else {
        const b = tr.obstacles[o.i], x0 = b.min[0], y0 = b.min[1], z0 = b.min[2], x1 = b.max[0], y1 = b.max[1], z1 = b.max[2];
        const faces = [[[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], '#b4463a'], [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], '#8f362d'],
          [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], '#b4463a'], [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], '#8f362d'], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], '#d9695a']];
        for (const f of faces) poly(ctx, f.slice(0, 4), f[4], '#2a1411', 1);
      }
    }
    if (S.cam === 'chase') drawDrone(ctx);
  }

  function drawDrone(ctx) {
    const q = S.quad, R = F.rot(q.q), p = q.p, arm = 0.14, s = Math.SQRT1_2;
    const w = b => { const v = mulR(R, b); return [p[0] + v[0], p[1] + v[1], p[2] + v[2]]; };
    const tips = [[arm * s, arm * s, 0], [arm * s, -arm * s, 0], [-arm * s, -arm * s, 0], [-arm * s, arm * s, 0]];
    tips.forEach((t, i) => { line(ctx, p, w(t), '#20262c', 4); const k = 12, ring = []; for (let j = 0; j < k; j++) { const a = j / k * Math.PI * 2; ring.push(w([t[0] + Math.cos(a) * 0.07, t[1] + Math.sin(a) * 0.07, 0.01])); } poly(ctx, ring, i < 2 ? 'rgba(255,90,70,0.55)' : 'rgba(230,230,230,0.5)'); });
    poly(ctx, [w([0.06, 0.03, 0.02]), w([0.06, -0.03, 0.02]), w([-0.06, -0.03, 0.02]), w([-0.06, 0.03, 0.02])], '#2d3640', '#8aa');
    line(ctx, p, [p[0], p[1], 0], 'rgba(0,0,0,0.25)', 1);
  }

  // ----------------------------------------------------------------------- OSD
  function osd() {
    const c = $('#fpvOsd'), g = c.getContext('2d');
    g.clearRect(0, 0, W, H);
    const q = S.quad, sp = Math.hypot(q.v[0], q.v[1], q.v[2]);
    g.font = '600 13px ui-monospace,Consolas,monospace'; g.textBaseline = 'top';
    const shadow = (txt, x, y, col, align) => { g.textAlign = align || 'left'; g.fillStyle = 'rgba(0,0,0,.6)'; g.fillText(txt, x + 1, y + 1); g.fillStyle = col || '#fff'; g.fillText(txt, x, y); };
    const live = !S.replay;
    shadow(S.armed ? 'ARMED' : 'DISARMED', 10, 8, S.armed ? '#7dff9b' : '#ffcf6b');
    shadow(`ALT ${q.p[2].toFixed(1)} m`, 10, 26); shadow(`SPD ${sp.toFixed(1)} m/s`, 10, 44);
    shadow(`GATE ${Math.min(S.gate + 0, S.track ? S.track.gates.length : 0)}/${S.track ? S.track.gates.length : 0}`, W - 10, 8, '#ffcf6b', 'right');
    shadow(`T ${S.flightT.toFixed(1)} s`, W - 10, 26, '#fff', 'right');
    if (S.rec) shadow('● REC', W - 10, 44, '#ff5a5a', 'right');
    if (live && S.ai) shadow('AI AUTOPILOT', W / 2, 8, '#6ad7ff', 'center');
    if (S.replay) shadow('REPLAY', W / 2, 8, '#6ad7ff', 'center');
    // throttle bar
    g.strokeStyle = 'rgba(255,255,255,.8)'; g.strokeRect(10, 70, 10, 90);
    const thr = clamp((S.act[3] + 1) / 2, 0, 1); g.fillStyle = '#7dff9b'; g.fillRect(11, 70 + 89 * (1 - thr), 8, 89 * thr);
    const hov = 1 / S.spec.twr; g.fillStyle = '#fff'; g.fillRect(6, 70 + 90 * (1 - hov), 18, 1);
    // gimbals
    const gim = (x, y, vx, vy) => { g.strokeStyle = 'rgba(255,255,255,.7)'; g.strokeRect(x, y, 56, 56); g.beginPath(); g.moveTo(x + 28, y); g.lineTo(x + 28, y + 56); g.moveTo(x, y + 28); g.lineTo(x + 56, y + 28); g.strokeStyle = 'rgba(255,255,255,.25)'; g.stroke(); g.fillStyle = '#ff9f1a'; g.beginPath(); g.arc(x + 28 + vx * 26, y + 28 - vy * 26, 4, 0, 7); g.fill(); };
    gim(10, H - 66, S.act[2], S.act[3]); gim(W - 66, H - 66, S.act[0], S.act[1]);
    // next-gate reticle / arrow
    if (S.track && S.gate < S.track.gates.length) {
      const gp = S.track.gates[S.gate].pos, c = toCam(gp);
      const col = '#ffa31a';
      if (c[2] > 0.3) { const s = scr(c); if (s[0] > 20 && s[0] < W - 20 && s[1] > 20 && s[1] < H - 20) { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.arc(s[0], s[1], 8, 0, 7); g.stroke(); g.fillStyle = col; g.fillText(Math.hypot(...sub(gp, q.p)).toFixed(0) + 'm', s[0] + 12, s[1] - 6); return banner(); } }
      const a = Math.atan2(-c[1], c[0] * (c[2] < 0 ? -1 : 1)), ex = W / 2 + Math.cos(a) * (H / 2 - 40), ey = H / 2 + Math.sin(a) * (H / 2 - 40);
      g.save(); g.translate(ex, ey); g.rotate(a); g.fillStyle = col; g.beginPath(); g.moveTo(14, 0); g.lineTo(-8, 9); g.lineTo(-8, -9); g.fill(); g.restore();
    }
    banner();
  }
  function banner() {
    const b = $('#fpvBanner');
    let msg = '';
    if (S.replay) msg = '';
    else if (S.ended === 'crash') msg = 'CRASHED — press R to reset';
    else if (S.ended === 'complete') msg = 'COURSE COMPLETE — press R to fly again';
    else if (!S.armed) msg = S.thrWarn ? 'Lower the throttle stick to arm' : 'Press SPACE to arm, then raise throttle to lift off';
    b.textContent = msg; b.classList.toggle('hidden', !msg);
  }

  // --------------------------------------------------------------------- input
  function readGamepad() {
    const pads = (navigator.getGamepads && navigator.getGamepads()) || [];
    for (const p of pads) if (p && p.connected) return p;
    return null;
  }
  function readSticks(dt) {
    const sel = $('#fpvInput').value, pad = readGamepad();
    const useKb = sel === 'keyboard' || (sel === 'auto' && !pad);
    let s;
    if (!useKb && pad) {
      const m = S.map, ax = (def) => { let v = pad.axes[def[0]] || 0; if (Math.abs(v) < 0.04) v = 0; return def[1] ? -v : v; };
      const thrRaw = ax(m.thr);
      if (m.integrate) S.thrInt = clamp(S.thrInt + thrRaw * dt * 1.2, -1, 1); else S.thrInt = thrRaw;
      s = [ax(m.roll), ax(m.pitch), ax(m.yaw), S.thrInt];
      S.pilot = 'gamepad: ' + (pad.id || '').slice(0, 60);
      if (pad.buttons[0] && pad.buttons[0].pressed && !S.padBtn) { S.padBtn = true; toggleArm(); }
      if (!(pad.buttons[0] && pad.buttons[0].pressed)) S.padBtn = false;
    } else {
      const k = S.keys, tgt = [(k.has('ArrowRight') ? 1 : 0) - (k.has('ArrowLeft') ? 1 : 0), (k.has('ArrowUp') ? 1 : 0) - (k.has('ArrowDown') ? 1 : 0), (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0)];
      for (let i = 0; i < 3; i++) { const rate = tgt[i] === 0 ? 9 : 5; const d = tgt[i] - S.kb[i]; S.kb[i] += clamp(d, -rate * dt, rate * dt); }
      if (k.has('KeyW')) S.thrInt = clamp(S.thrInt + 0.9 * dt, -1, 1);
      if (k.has('KeyS')) S.thrInt = clamp(S.thrInt - 0.9 * dt, -1, 1);
      if (k.has('KeyH')) S.thrInt = S.spec ? 2 / S.spec.twr - 1 : -0.5;
      if (k.has('KeyX')) S.thrInt = -1;
      s = [S.kb[0], S.kb[1], S.kb[2], S.thrInt];
      S.pilot = 'keyboard';
    }
    return s;
  }

  // ---------------------------------------------------------------- flight flow
  function toggleArm() {
    if (S.replay || S.ended) return;
    if (!S.armed) {
      const usingKb = $('#fpvInput').value === 'keyboard' || !readGamepad();
      if (usingKb) S.thrInt = -1;                       // keyboard: arming always starts at zero throttle
      else if (S.thrInt > -0.6) { S.thrWarn = true; setTimeout(() => { S.thrWarn = false; }, 2500); return; }
      S.armed = true; S.flightT = 0; S.events = []; S.maxSpeed = 0; S.pathLen = 0; S.prevAct = [0, 0, 0, -1];
      startRecording();
      setStatus('Armed — recording started.');
    } else finishFlight('disarm');
  }

  function resetFlight(keepTrack) {
    if (S.rec) finishFlight('reset');
    const tr = S.track;
    S.quad = F.makeQuad();
    if (tr) { S.quad.p = tr.start.pos.slice(); S.quad.q = F.quatFromYaw(tr.start.yaw); }
    S.armed = false; S.ended = null; S.gate = 0; S.flightT = 0; S.gust = [0, 0, 0]; S.thrInt = -1; S.kb = [0, 0, 0];
    S.prevAct = [0, 0, 0, -1]; S.act = [0, 0, 0, -1]; S.endTimer = 0; S.replay = null;
    const a = Math.random() * Math.PI * 2, wb = parseFloat($('#fpvWind').value) || 0;
    S.windBase = [Math.cos(a) * wb, Math.sin(a) * wb, 0];
  }

  async function newTrack() {
    const q = new URLSearchParams({ seed: $('#fpvSeed').value || '1', gates: $('#fpvGates').value, difficulty: $('#fpvDiff').value, obstacles: $('#fpvObst').value });
    try { S.track = await (await fetch('/api/fpv/track?' + q)).json(); } catch (e) { setStatus('Could not load track: ' + e.message); return; }
    resetFlight();
  }

  function setStatus(t) { const e = $('#fpvStatus'); if (e) e.textContent = t; }

  // ------------------------------------------------------------------ recording
  const REC_COLS = ['t', 'sr', 'sp', 'sy', 'st', 'ar', 'ap', 'ay', 'at', 'px', 'py', 'pz', 'vx', 'vy', 'vz', 'qw', 'qx', 'qy', 'qz', 'wx', 'wy', 'wz', 'thr', 'gate', 'windx', 'windy', 'windz', 'armed'];
  function startRecording() {
    const rid = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : (Date.now().toString(36) + Math.random().toString(36).slice(2, 12));
    const rec = { id: 'rec-' + rid, cols: Object.fromEntries(REC_COLS.map(c => [c, []])), video: null, chunks: [], mime: '', t0: performance.now(), wantVideo: $('#fpvRecVideo').checked && S.cam === 'fpv' };
    if (rec.wantVideo && window.MediaRecorder) {
      try {
        const stream = $('#fpvCam').captureStream(30);
        rec.mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find(m => MediaRecorder.isTypeSupported(m)) || '';
        rec.video = new MediaRecorder(stream, rec.mime ? { mimeType: rec.mime, videoBitsPerSecond: 2_500_000 } : { videoBitsPerSecond: 2_500_000 });
        rec.video.ondataavailable = e => { if (e.data && e.data.size) rec.chunks.push(e.data); };
        rec.video.start(1000);
      } catch (e) { rec.video = null; }
    }
    S.rec = rec;
  }
  function logRow(pre, act, sticks) {
    const c = S.rec.cols, w = [S.windBase[0] + S.gust[0], S.windBase[1] + S.gust[1], S.windBase[2] + S.gust[2]];
    const row = [S.flightT, sticks[0], sticks[1], sticks[2], sticks[3], act[0], act[1], act[2], act[3], pre.p[0], pre.p[1], pre.p[2], pre.v[0], pre.v[1], pre.v[2], pre.q[0], pre.q[1], pre.q[2], pre.q[3], pre.w[0], pre.w[1], pre.w[2], pre.thr, S.gate, w[0], w[1], w[2], 1];
    for (let i = 0; i < REC_COLS.length; i++) c[REC_COLS[i]].push(row[i]);
  }

  async function finishFlight(reason) {
    const rec = S.rec; S.rec = null; S.armed = false;
    if (!rec) return;
    // snapshot everything the upload needs *now*: the user may reset / change course while the video finalises
    rec.snap = { track: S.track, gates: S.gate, ai: S.ai, policyId: S.policyId, pilot: S.pilot, mode: S.mode, cam: S.cam,
      windBase: S.windBase.slice(), events: S.events.slice(), gust: parseFloat($('#fpvGust').value) || 0 };
    const n = rec.cols.t.length;
    const stopVideo = () => new Promise(res => { if (!rec.video || rec.video.state === 'inactive') return res(); rec.video.onstop = () => res(); try { rec.video.stop(); } catch (e) { res(); } });
    await stopVideo();
    if (n < 25) { setStatus('Flight too short to save (discarded).'); return; }
    if (!$('#fpvAutoSave').checked) { S.pending = { rec, reason }; setStatus('Flight finished — press “Save last flight”.'); $('#fpvSaveBtn').classList.remove('hidden'); return; }
    await uploadFlight(rec, reason);
  }

  // ---------------------------------------------------- pending uploads (IndexedDB)
  // A finished recording is stored in the browser until the server confirms it, so a failed upload
  // (server down, disk full, network) never loses a flight. The recording id makes retries idempotent.
  const IDB = { db: null };
  function idbOpen() {
    if (IDB.db) return Promise.resolve(IDB.db);
    return new Promise((res, rej) => {
      try {
        const r = indexedDB.open('spatial3d-flights', 1);
        r.onupgradeneeded = () => r.result.createObjectStore('pending', { keyPath: 'id' });
        r.onsuccess = () => { IDB.db = r.result; res(IDB.db); };
        r.onerror = () => rej(r.error);
      } catch (e) { rej(e); }
    });
  }
  async function idbDo(mode, fn) {
    try {
      const db = await idbOpen();
      return await new Promise((res, rej) => { const tx = db.transaction('pending', mode); const st = tx.objectStore('pending'); const r = fn(st); tx.oncomplete = () => res(r && r.result); tx.onerror = () => rej(tx.error); });
    } catch (e) { return null; }                    // private mode / blocked storage: upload still works, just no safety copy
  }
  const pendingPut = p => idbDo('readwrite', st => st.put(p));
  const pendingDel = id => idbDo('readwrite', st => st.delete(id));
  const pendingAll = () => idbDo('readonly', st => st.getAll()).then(x => x || []);
  async function refreshPendingButton() {
    const n = (await pendingAll()).length, b = $('#fpvRetryBtn'); if (!b) return;
    b.textContent = `Retry upload (${n} pending)`; b.classList.toggle('hidden', n === 0);
  }
  async function postPending(p) {
    const fd = new FormData();
    fd.append('meta', JSON.stringify(p.meta));
    fd.append('log', new Blob([p.log], { type: 'application/json' }), 'log.json');
    if (p.video) fd.append('video', p.video, 'video.webm');
    const r = await fetch('/api/flights', { method: 'POST', body: fd });
    if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail || d; } catch (e) { } throw new Error(d); }
    const j = await r.json();
    await pendingDel(p.id);
    return j;
  }
  async function retryPending() {
    const list = await pendingAll(); let ok = 0, fail = '';
    for (const p of list) { try { await postPending(p); ok++; } catch (e) { fail = e.message; } }
    setStatus(`${ok} pending flight(s) uploaded${fail ? '; still failing: ' + fail : ''}.`);
    refreshPendingButton(); if (ok && window.Spatial3DFlights) window.Spatial3DFlights.refresh();
  }

  async function uploadFlight(rec, reason) {
    const c = rec.cols, n = c.t.length;
    const s = rec.snap, tr = s.track, gates = s.gates;
    const meta = {
      name: ($('#fpvName').value || '').trim() || (s.ai ? 'AI flight' : 'Manual flight') + ' ' + new Date().toLocaleTimeString(),
      source: s.ai ? 'sim-ai' : 'sim-manual', pilot: s.ai ? 'policy ' + s.policyId : s.pilot, flight_mode: s.ai ? 'ai' : s.mode, policy_id: s.ai ? s.policyId : undefined,
      camera: { view: s.cam, hfov_deg: S.spec.cam.hfov_deg, tilt_deg: S.spec.cam.tilt_deg, width: W, height: H },
      env: { wind_base: s.windBase.map(x => +x.toFixed(3)), gust_sigma: s.gust, gravity: S.spec.g, spec: S.spec },
      track: tr, events: s.events, video_fps: 30, client: navigator.userAgent.slice(0, 120),
      summary: { crashed: reason === 'crash', complete: reason === 'complete', gates, reason },
      client_id: rec.id,
    };
    const p = { id: rec.id, created: Date.now(), meta, log: JSON.stringify({ dt: S.spec.dt, cols: c }),
      video: rec.chunks.length ? new Blob(rec.chunks, { type: rec.mime || 'video/webm' }) : null };
    await pendingPut(p);                            // safety copy first
    setStatus(`Saving flight (${n} samples${p.video ? ' + video' : ''})…`);
    try {
      const j = await postPending(p);
      setStatus(`Saved “${j.name}” — ${j.summary.duration_s}s, ${j.summary.gates}/${j.summary.gates_total} gates${j.has_video ? ', video' : ''}.`);
      $('#fpvSaveBtn').classList.add('hidden'); S.pending = null;
      if (window.Spatial3DFlights) window.Spatial3DFlights.refresh();
    } catch (e) { setStatus('Save failed: ' + e.message + ' — the flight is kept in this browser; use “Retry upload”.'); }
    refreshPendingButton();
  }

  // --------------------------------------------------------------------- physics
  function physicsStep() {
    const sp = S.spec, dt = sp.dt;
    const sticks = S.replay ? [0, 0, 0, -1] : readSticks(dt);
    S.sticks = sticks;
    let act;
    if (S.ai && S.policy && S.armed && !S.ended) {
      act = S.policy.act(F.observe(S.quad, S.track.gates, S.gate, S.prevAct));
    } else if (S.mode === 'angle') act = F.assist(S.quad, sticks, 45, 6);
    else act = sticks.slice();
    S.act = act;
    if (!S.armed || S.ended) return;
    // gusts (Ornstein-Uhlenbeck)
    const sg = parseFloat($('#fpvGust').value) || 0;
    if (sg > 0) for (let i = 0; i < 3; i++) { const z = Math.sqrt(-2 * Math.log(Math.random() + 1e-12)) * Math.cos(2 * Math.PI * Math.random()); S.gust[i] += -S.gust[i] / sp.gust_tau * dt + sg * Math.sqrt(2 * dt / sp.gust_tau) * z; }
    else S.gust = [0, 0, 0];
    const wind = [S.windBase[0] + S.gust[0], S.windBase[1] + S.gust[1], S.windBase[2] + S.gust[2]];
    const pre = { p: S.quad.p.slice(), v: S.quad.v.slice(), q: S.quad.q.slice(), w: S.quad.w.slice(), thr: S.quad.thr };
    if (S.rec) logRow(pre, act, sticks);
    const groundCrash = F.step(S.quad, act, wind, true);
    S.flightT += dt;
    S.prevAct = act.slice();
    const sp3 = Math.hypot(...S.quad.v); if (sp3 > S.maxSpeed) S.maxSpeed = sp3;
    // gates
    const tr = S.track;
    if (S.gate < tr.gates.length) {
      const r = F.gateCross(pre.p, S.quad.p, tr.gates[S.gate], tr.radius);
      if (r.passed) { S.events.push({ t: +S.flightT.toFixed(2), type: 'gate', i: S.gate }); S.gate++; if (S.gate >= tr.gates.length) { S.ended = 'complete'; S.endTimer = 1.5; S.events.push({ t: +S.flightT.toFixed(2), type: 'complete' }); } }
      else if (r.cross) S.events.push({ t: +S.flightT.toFixed(2), type: 'gate_miss', i: S.gate, d: +r.miss.toFixed(2) });
    }
    if (groundCrash || F.hitsObstacle(S.quad.p, tr.obstacles)) { S.ended = 'crash'; S.endTimer = 1.0; S.events.push({ t: +S.flightT.toFixed(2), type: 'crash' }); }
    if (S.ended) { S.ending = true; }
  }

  // ------------------------------------------------------------------ replay
  async function playReplay(id) {
    const [meta, log] = await Promise.all([fetch('/api/flights/' + id).then(r => r.json()), fetch('/api/flights/' + id + '/log').then(r => r.json())]);
    if (S.rec) finishFlight('reset');
    S.track = meta.track; S.ai = false; S.armed = false; S.ended = null;
    const tt = log.cols.t;
    // Replay clock = the log's own timestamps (10 Hz Liftoff replays, 50 Hz sim logs, irregular
    // telemetry all play in real time at 1x). R.t is seconds on the log's time axis.
    S.replay = { cols: log.cols, t: tt[0], t0: tt[0], t1: tt[tt.length - 1], speed: 1, paused: false, n: tt.length, meta,
      video: null, videoOffset: 0, hint: 0 };
    // flown path as a trail (sub-sampled), split at respawns so teleports don't draw a line
    const c = log.cols, k = Math.max(1, Math.ceil(c.t.length / 1500)), path = [];
    let prevI = -1;
    for (let i = 0; i < c.t.length; i += k) {
      const p = [c.px[i], c.py[i], c.pz[i]];
      if (prevI >= 0) {
        const d = Math.hypot(p[0] - c.px[prevI], p[1] - c.py[prevI], p[2] - c.pz[prevI]);
        if (d > 80 * (c.t[i] - c.t[prevI]) + 5) path.push(null);       // respawn: break the trail
      }
      path.push(p); prevI = i;
    }
    S.replay.path = path;
    S.cam = $('#fpvCamSel').value;
    setStatus(`Replaying “${meta.name}” (${log.cols.t.length} samples).`);
  }
  function replayIndex(R, t) {             // last sample with time <= t (binary search, cached hint)
    const ts = R.cols.t;
    let i = R.hint;
    if (i < 0 || i >= ts.length || ts[i] > t || (i + 1 < ts.length && ts[i + 1] <= t)) {
      let lo = 0, hi = ts.length - 1;
      while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ts[m] <= t) lo = m; else hi = m - 1; }
      i = lo;
    }
    R.hint = i; return i;
  }
  function applyReplay(R) {
    const c = R.cols, i = replayIndex(R, R.t), j = Math.min(i + 1, R.n - 1);
    const span = c.t[j] - c.t[i], f = span > 1e-9 ? Math.min(1, Math.max(0, (R.t - c.t[i]) / span)) : 0;
    const jump = Math.hypot(c.px[j] - c.px[i], c.py[j] - c.py[i], c.pz[j] - c.pz[i]) > 80 * span + 5;  // respawn
    const g = jump ? 0 : f, L = (a, b) => a + (b - a) * g;
    S.quad.p = [L(c.px[i], c.px[j]), L(c.py[i], c.py[j]), L(c.pz[i], c.pz[j])];
    let qj = [c.qw[j], c.qx[j], c.qy[j], c.qz[j]], qi = [c.qw[i], c.qx[i], c.qy[i], c.qz[i]];
    if (qi[0] * qj[0] + qi[1] * qj[1] + qi[2] * qj[2] + qi[3] * qj[3] < 0) qj = qj.map(x => -x);   // shortest arc
    const q = qi.map((x, k) => L(x, qj[k])), qn = Math.hypot(...q) || 1;
    S.quad.q = q.map(x => x / qn);
    S.quad.v = [L(c.vx[i], c.vx[j]), L(c.vy[i], c.vy[j]), L(c.vz[i], c.vz[j])];
    S.act = [c.ar[i], c.ap[i], c.ay[i], c.at[i]];
    S.gate = c.gate[i]; S.flightT = R.t - R.t0; S.armed = true;
  }
  function replayStep(dt) {
    const R = S.replay; if (!R) return;
    if (R.video && !R.video.paused && !R.video.seeking) {
      R.t = R.t0 + R.video.currentTime + R.videoOffset;           // recorded video is the master clock
      R.paused = false;
    } else if (!R.paused) {
      R.t += dt * R.speed;
    }
    if (R.t >= R.t1) { R.t = R.t1; R.paused = true; }
    applyReplay(R);
  }

  // ------------------------------------------------------------------- main loop
  function frame(ts) {
    S.raf = 0;
    if (!S.visible) return;
    const dtReal = Math.min(0.1, (ts - (S.last || ts)) / 1000); S.last = ts;
    if (S.replay) replayStep(dtReal);
    else {
      S.acc += dtReal;
      const dt = S.spec.dt;
      while (S.acc >= dt) { physicsStep(); S.acc -= dt; }
      if (S.ended && S.endTimer > 0) { S.endTimer -= dtReal; if (S.endTimer <= 0 && S.rec) finishFlight(S.ended === 'crash' ? 'crash' : 'complete'); }
    }
    render(); osd();
    S.raf = requestAnimationFrame(frame);
  }
  function setVisible(v) {
    S.visible = v;
    if (v && S.ready && !S.raf) { S.last = 0; S.raf = requestAnimationFrame(frame); }
    if (!v) S.acc = 0;
  }

  // ------------------------------------------------------------------------ UI
  function renderMapUI() {
    const roles = [['roll', 'Roll (aileron)'], ['pitch', 'Pitch (elevator)'], ['yaw', 'Yaw (rudder)'], ['thr', 'Throttle']];
    $('#fpvMap').innerHTML = roles.map(([k, label]) => `<label>${label}<span class="mrow"><select data-k="${k}">${[0, 1, 2, 3, 4, 5, 6, 7].map(i => `<option value="${i}" ${S.map[k][0] === i ? 'selected' : ''}>axis ${i}</option>`).join('')}</select><label class="chk"><input type="checkbox" data-inv="${k}" ${S.map[k][1] ? 'checked' : ''}> invert</label><span class="axbar"><i data-bar="${k}"></i></span></span></label>`).join('')
      + `<label class="chk"><input type="checkbox" id="fpvIntegrate" ${S.map.integrate ? 'checked' : ''}> Throttle stick springs back to centre (integrate it)</label>`;
    $('#fpvMap').querySelectorAll('select').forEach(s => s.addEventListener('change', () => { S.map[s.dataset.k][0] = +s.value; saveMap(); }));
    $('#fpvMap').querySelectorAll('[data-inv]').forEach(s => s.addEventListener('change', () => { S.map[s.dataset.inv][1] = s.checked; saveMap(); }));
    $('#fpvIntegrate').addEventListener('change', e => { S.map.integrate = e.target.checked; saveMap(); });
  }
  function padInfo() {
    const pad = readGamepad();
    const e = $('#fpvPad'); if (!e) return;
    if (!S.visible) return;
    e.textContent = pad ? `Controller: ${pad.id.slice(0, 48)} (${pad.axes.length} axes)` : 'No controller detected — using keyboard. Plug in a gamepad/RC radio and move a stick.';
    if (pad) for (const k of ['roll', 'pitch', 'yaw', 'thr']) { const b = $(`[data-bar="${k}"]`); if (b) { const v = (pad.axes[S.map[k][0]] || 0) * (S.map[k][1] ? -1 : 1); b.style.left = (50 + 50 * clamp(v, -1, 1)) + '%'; } }
  }

  async function loadPolicies() {
    try {
      const list = await (await fetch('/api/policies')).json();
      const sel = $('#fpvPolicy'), cur = sel.value;
      sel.innerHTML = '<option value="">— none —</option>' + list.map(p => `<option value="${p.id}">${esc(p.name)} · ${p.eval ? Math.round(p.eval.success_rate * 100) + '% success' : ''}</option>`).join('');
      if (cur) sel.value = cur;
    } catch (e) { }
  }
  async function selectPolicy(id) {
    S.policyId = id; S.policy = null; S.ai = false; $('#fpvAI').textContent = 'AI autopilot: off'; $('#fpvAI').classList.remove('on');
    if (!id) return;
    try {
      const j = await (await fetch(`/api/jobs/${id}/files/policy.json`)).json();
      S.policy = new F.Policy(j); setStatus('Policy loaded. Arm, then switch the AI autopilot on.');
    } catch (e) { setStatus('Could not load policy: ' + e.message); }
  }

  function bind() {
    document.addEventListener('keydown', e => {
      if (!S.visible || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
      if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
      if (e.repeat) return;
      S.keys.add(e.code);
      if (e.code === 'Space') toggleArm();
      if (e.code === 'KeyR') resetFlight();
      if (e.code === 'KeyV') { S.cam = S.cam === 'fpv' ? 'chase' : 'fpv'; $('#fpvCamSel').value = S.cam; }
      if (e.code === 'KeyM') { S.mode = S.mode === 'angle' ? 'acro' : 'angle'; $('#fpvMode').value = S.mode; }
    });
    document.addEventListener('keyup', e => S.keys.delete(e.code));
    window.addEventListener('blur', () => S.keys.clear());
    $('#fpvArm').addEventListener('click', toggleArm);
    $('#fpvReset').addEventListener('click', () => resetFlight());
    $('#fpvNew').addEventListener('click', () => { $('#fpvSeed').value = Math.floor(Math.random() * 99999); newTrack(); });
    ['fpvSeed', 'fpvGates', 'fpvDiff', 'fpvObst'].forEach(id => $('#' + id).addEventListener('change', newTrack));
    $('#fpvCamSel').addEventListener('change', e => { S.cam = e.target.value; });
    $('#fpvMode').addEventListener('change', e => { S.mode = e.target.value; });
    $('#fpvPolicy').addEventListener('change', e => selectPolicy(e.target.value));
    $('#fpvAI').addEventListener('click', () => {
      if (!S.policy) { setStatus('Choose a trained policy first (train one in the “AI training” tab).'); return; }
      S.ai = !S.ai; $('#fpvAI').textContent = 'AI autopilot: ' + (S.ai ? 'ON' : 'off'); $('#fpvAI').classList.toggle('on', S.ai);
    });
    $('#fpvSaveBtn').addEventListener('click', () => { if (S.pending) uploadFlight(S.pending.rec, S.pending.reason); });
    $('#fpvRetryBtn').addEventListener('click', retryPending);
    refreshPendingButton();
    $('#fpvPresetBtns').addEventListener('click', e => { const k = e.target.dataset.preset; if (k) { S.map = JSON.parse(JSON.stringify(MAPS[k])); saveMap(); renderMapUI(); } });
    renderMapUI();
    setInterval(padInfo, 250);
    window.addEventListener('gamepadconnected', padInfo);
  }

  async function init() {
    try { S.spec = await (await fetch('/api/fpv/spec')).json(); } catch (e) { return; }
    F.configure(S.spec);
    bind();
    S.ready = true;
    await newTrack(); await loadPolicies();
    if (S.visible) setVisible(true);
  }

  window.Spatial3DFPV = {
    setVisible, playReplay, loadPolicies,
    useReplayControl: (what, v) => {
      const R = S.replay; if (!R) return;
      if (what === 'pause') { R.paused = !R.paused; if (R.video) { if (R.paused) R.video.pause(); else R.video.play().catch(() => { }); } }
      if (what === 'speed') { R.speed = v; if (R.video) R.video.playbackRate = v; }
      if (what === 'seek') {
        R.t = R.t0 + v * (R.t1 - R.t0); R.paused = true;
        if (R.video) { R.video.pause(); R.video.currentTime = Math.max(0, R.t - R.t0 - R.videoOffset); }
        applyReplay(R); render(); osd();
      }
      if (what === 'stop') { if (R.video) R.video.pause(); resetFlight(); }
    },
    /* Lock the replay to a recorded video. offset = log time (s) at which the video's first frame was taken. */
    attachVideo: (el, offset) => { const R = S.replay; if (!R) return; R.video = el; R.videoOffset = offset || 0; },
    replayState: () => S.replay ? { t: S.replay.t - S.replay.t0, duration: S.replay.t1 - S.replay.t0,
      frac: (S.replay.t - S.replay.t0) / Math.max(1e-9, S.replay.t1 - S.replay.t0), paused: S.replay.paused } : null,
    /* For tests: advance the replay clock by dt seconds of wall time and report the log time. */
    _replayTick: dt => { replayStep(dt); return S.replay ? S.replay.t - S.replay.t0 : null; },
    _pending: { all: pendingAll, retry: retryPending },
    /* Deterministic stepping (used by automated tests / headless tools): run `sec` of simulated time now. */
    advance: sec => {
      const n = Math.round(sec / S.spec.dt);
      for (let i = 0; i < n; i++) {
        physicsStep();
        if (S.ended && S.endTimer > 0) { S.endTimer -= S.spec.dt; if (S.endTimer <= 0 && S.rec) finishFlight(S.ended === 'crash' ? 'crash' : 'complete'); }
      }
      render(); osd();
    },
    flyPolicy: async id => { await loadPolicies(); $('#fpvPolicy').value = id; await selectPolicy(id); },
    _state: S,
  };
  window.addEventListener('spatial3d:view', e => setVisible(e.detail === 'fly'));
  init();
})();
