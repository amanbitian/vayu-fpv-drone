'use strict';
/* FPV simulation core: quadrotor dynamics, gate logic, observations and the MLP policy.
   Line-for-line mirror of spatial3d/fpv/{dynamics,env,policy}.py (verified by tests/test_fpv.py).
   Works in the browser (window.FPVCore) and in node (module.exports). */
(function (root) {
  const C = {};
  let SP = null;

  C.configure = function (spec) { SP = spec; C.spec = spec; };
  const curve = x => (1 - SP.expo) * x + SP.expo * x * x * x;
  const clamp = (x, a, b) => x < a ? a : x > b ? b : x;

  C.makeQuad = function () { return { p: [0, 0, 0], v: [0, 0, 0], q: [1, 0, 0, 0], w: [0, 0, 0], thr: 0 }; };

  C.quatFromYaw = function (yaw) { return [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)]; };
  C.yawOf = function (q) { const [w, x, y, z] = q; return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); };
  C.quatFromEuler = function (roll, pitch, yaw) {
    const cr = Math.cos(roll / 2), sr = Math.sin(roll / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2), cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2);
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy];
  };
  C.rot = function (q) {          // row-major 3x3 body->world
    const [w, x, y, z] = q;
    return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
  };
  const qmul = (a, b) => [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
  // world -> body: R^T x
  C.toBody = function (R, x) {
    return [R[0] * x[0] + R[3] * x[1] + R[6] * x[2], R[1] * x[0] + R[4] * x[1] + R[7] * x[2], R[2] * x[0] + R[5] * x[1] + R[8] * x[2]];
  };

  /* One dt of flight. act = [roll, pitch, yaw, throttle] in [-1,1]. Returns true on ground crash. */
  C.step = function (S, act, wind, armed) {
    const dt = SP.dt, g = SP.g, mr = SP.max_rate;
    const a = act.map(x => clamp(x, -1, 1));
    let cr = mr[0] * curve(a[0]), cp = mr[1] * curve(a[1]), cy = -mr[2] * curve(a[2]);
    let tc = clamp((a[3] + 1) * 0.5, 0, 1);
    if (!armed) { cr = cp = cy = 0; tc = 0; }
    const ar = 1 - Math.exp(-dt / SP.tau_rate), at = 1 - Math.exp(-dt / SP.tau_thrust);
    S.w[0] += (cr - S.w[0]) * ar; S.w[1] += (cp - S.w[1]) * ar; S.w[2] += (cy - S.w[2]) * ar;
    S.thr += (tc - S.thr) * at;
    const R = C.rot(S.q), T = S.thr * SP.twr * g;
    const ax = R[2] * T - SP.drag * (S.v[0] - wind[0]);
    const ay = R[5] * T - SP.drag * (S.v[1] - wind[1]);
    const az = R[8] * T - SP.drag * (S.v[2] - wind[2]) - g;
    S.v[0] += ax * dt; S.v[1] += ay * dt; S.v[2] += az * dt;
    S.p[0] += S.v[0] * dt; S.p[1] += S.v[1] * dt; S.p[2] += S.v[2] * dt;
    const n = Math.hypot(S.w[0], S.w[1], S.w[2]), half = 0.5 * dt;
    const k = n < 1e-9 ? half : Math.sin(n * half) / Math.max(n, 1e-12);
    let q = qmul(S.q, [Math.cos(n * half), S.w[0] * k, S.w[1] * k, S.w[2] * k]);
    const ql = Math.hypot(q[0], q[1], q[2], q[3]);
    S.q = q.map(x => x / ql);
    let crashed = false;
    if (S.p[2] <= 0) {
      const q1 = S.q, upz = 1 - 2 * (q1[1] * q1[1] + q1[2] * q1[2]);
      const speed = Math.hypot(S.v[0], S.v[1], S.v[2]);
      crashed = speed > SP.ground.crash_speed || upz < SP.ground.min_up;
      S.p[2] = 0; S.v[2] = Math.max(S.v[2], 0);
      if (!crashed) {
        S.v[0] *= SP.ground.friction; S.v[1] *= SP.ground.friction;
        S.q = C.quatFromYaw(C.yawOf(S.q)); S.w[0] = 0; S.w[1] = 0;
      }
    }
    return crashed;
  };

  /* Observation vector (23) - same layout as spatial3d.fpv.env.observe. */
  C.observe = function (S, gates, idx, prev) {
    const G = gates.length, i0 = Math.min(idx, G - 1), c0 = gates[i0].pos, n0 = gates[i0].normal;
    const c1 = idx + 1 < G ? gates[idx + 1].pos : [c0[0] + n0[0] * 6, c0[1] + n0[1] * 6, c0[2] + n0[2] * 6];
    const R = C.rot(S.q), p = S.p, o = new Array(SP.obs_dim);
    const put = (off, v, s, lo, hi) => { for (let i = 0; i < 3; i++) { let x = v[i] * s; if (lo !== undefined) x = clamp(x, lo, hi); o[off + i] = x; } };
    put(0, C.toBody(R, S.v), 0.1);
    put(3, S.w, 0.125);
    put(6, C.toBody(R, [0, 0, 1]), 1);
    put(9, C.toBody(R, [c0[0] - p[0], c0[1] - p[1], c0[2] - p[2]]), 0.1, -3, 3);
    put(12, C.toBody(R, n0), 1);
    put(15, C.toBody(R, [c1[0] - p[0], c1[1] - p[1], c1[2] - p[2]]), 0.1, -3, 3);
    o[18] = p[2] / 5;
    for (let i = 0; i < 4; i++) o[19 + i] = prev[i];
    return o;
  };

  /* Did the segment pPrev->p cross gate `gate` (plane crossing)? passed = inside the ring. */
  C.gateCross = function (pPrev, p, gate, radius) {
    const c = gate.pos, n = gate.normal;
    const s0 = (pPrev[0] - c[0]) * n[0] + (pPrev[1] - c[1]) * n[1] + (pPrev[2] - c[2]) * n[2];
    const s1 = (p[0] - c[0]) * n[0] + (p[1] - c[1]) * n[1] + (p[2] - c[2]) * n[2];
    if (!(s0 < 0 && s1 >= 0)) return { cross: false, passed: false };
    const t = s0 === s1 ? 0 : s0 / (s0 - s1);
    const d = Math.hypot(pPrev[0] + (p[0] - pPrev[0]) * t - c[0], pPrev[1] + (p[1] - pPrev[1]) * t - c[1], pPrev[2] + (p[2] - pPrev[2]) * t - c[2]);
    return { cross: true, passed: d <= radius, miss: d };
  };

  C.hitsObstacle = function (p, boxes) {
    const m = SP.obstacle_margin;
    for (const b of boxes) {
      if (p[0] >= b.min[0] - m && p[0] <= b.max[0] + m && p[1] >= b.min[1] - m && p[1] <= b.max[1] + m && p[2] >= b.min[2] - m && p[2] <= b.max[2] + m) return true;
    }
    return false;
  };

  /* Angle-mode assist: stick -> tilt target -> rate stick (a pilot-side flight controller). */
  C.assist = function (S, sticks, maxTiltDeg, kp) {
    const R = C.rot(S.q), ub = C.toBody(R, [0, 0, 1]);
    const roll = Math.asin(clamp(ub[1], -1, 1)), pitchDown = Math.asin(clamp(-ub[0], -1, 1));
    const mt = maxTiltDeg * Math.PI / 180;
    const r = kp * (sticks[0] * mt - roll) / SP.max_rate[0];
    const p = kp * (sticks[1] * mt - pitchDown) / SP.max_rate[1];
    // invert the stick expo so the commanded rate is what the controller asked for
    const inv = y => { y = clamp(y, -1, 1); let x = y; for (let i = 0; i < 12; i++) x -= (curve(x) - y) / ((1 - SP.expo) + 3 * SP.expo * x * x); return clamp(x, -1, 1); };
    return [inv(r), inv(p), sticks[2], sticks[3]];
  };

  /* Deterministic tanh-MLP policy (policy.json written by spatial3d.fpv.policy). */
  C.Policy = function (json) {
    const L = json.layers;
    this.meta = json.meta || {};
    this.act = function (obs) {
      let x = obs;
      for (let li = 0; li < L.length; li++) {
        const W = L[li].W, b = L[li].b, y = new Array(b.length);
        for (let i = 0; i < b.length; i++) { let s = b[i]; const row = W[i]; for (let j = 0; j < x.length; j++) s += row[j] * x[j]; y[i] = li < L.length - 1 ? Math.tanh(s) : s; }
        x = y;
      }
      return x.map(v => clamp(v, -1, 1));
    };
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = C; else root.FPVCore = C;
})(typeof window !== 'undefined' ? window : globalThis);
