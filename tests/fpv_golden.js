'use strict';
// Runs the browser simulation core on a scripted input file and prints the resulting trajectory as JSON.
// Used by tests/test_fpv.py to prove the JS and Python simulators are the same machine.
const fs = require('fs');
const path = require('path');
const C = require(path.join(__dirname, '..', 'spatial3d', 'static', 'fpvcore.js'));
const spec = require(path.join(__dirname, '..', 'spatial3d', 'fpv', 'spec.json'));
C.configure(spec);
const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const S = C.makeQuad();
S.p = inp.p0.slice(); S.q = C.quatFromEuler(inp.rpy[0], inp.rpy[1], inp.rpy[2]); S.thr = inp.thr0;
const out = { states: [], crashed: [], obs: [], gate: [], policy: null };
let prev = [0, 0, 0, -0.5], idx = 0;
for (let i = 0; i < inp.acts.length; i++) {
  const a = inp.acts[i];
  const o = C.observe(S, inp.gates, Math.min(idx, inp.gates.length), prev);
  const pre = S.p.slice();
  const crashed = C.step(S, a, inp.wind, true);
  const g = idx < inp.gates.length ? C.gateCross(pre, S.p, inp.gates[idx], inp.radius) : { passed: false };
  if (g.passed) idx++;
  prev = a;
  out.states.push([...S.p, ...S.v, ...S.q, ...S.w, S.thr]);
  out.crashed.push(crashed); out.obs.push(o); out.gate.push(idx);
}
if (inp.policy) {
  const P = new C.Policy(inp.policy);
  out.policy = inp.policy_obs.map(o => P.act(o));
}
process.stdout.write(JSON.stringify(out));
