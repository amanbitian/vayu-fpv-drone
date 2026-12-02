/* Dependency-free sparse point cloud + camera path viewer (software rasterised on a 2D canvas). */
(function (global) {
  'use strict';

  function Viewer(host) {
    this.host = host;
    host.innerHTML =
      '<div class="vbar">' +
      '<button class="ghost on" data-v="orbit">Orbit</button>' +
      '<button class="ghost" data-v="xy">XY</button>' +
      '<button class="ghost" data-v="xz">XZ</button>' +
      '<button class="ghost" data-v="yz">YZ</button>' +
      '<button class="ghost" data-a="flip">Flip up</button>' +
      '<button class="ghost on" data-a="path">Path</button>' +
      '<button class="ghost on" data-a="cams">Cameras</button>' +
      '<button class="ghost" data-a="reset">Reset</button>' +
      '<span>Point size</span><input type="range" min="1" max="4" value="2" data-a="size">' +
      '</div><canvas></canvas><div class="vinfo"></div>';
    this.canvas = host.querySelector('canvas');
    this.ctx = this.canvas.getContext('2d');
    this.info = host.querySelector('.vinfo');
    this.scene = null;
    this.mode = 'orbit';
    this.yaw = 0.6; this.pitch = 0.5; this.zoom = 1; this.panX = 0; this.panY = 0;
    this.flip = 1; this.showPath = true; this.showCams = true; this.size = 2;
    this._bind();
    this._raf = 0;
    new ResizeObserver(() => this._resize()).observe(this.canvas);
    this._resize();
  }

  Viewer.prototype.setScene = function (scene) {
    this.scene = scene;
    var p = scene.positions;
    this.n = p.length / 3;
    this.pos = Float32Array.from(p);
    this.col = Uint8Array.from(scene.colors);
    var b = scene.bounds;
    this.c = b.center; this.r = b.radius || 1;
    this.traj = scene.trajectory || [];
    this.reset();
    this.info.textContent = scene.shown_points.toLocaleString() + ' of ' + scene.point_count.toLocaleString() +
      ' points · ' + scene.registered_images + ' registered cameras · arbitrary scale (not metric)';
  };

  Viewer.prototype.reset = function () {
    this.yaw = 0.6; this.pitch = 0.5; this.zoom = 1; this.panX = 0; this.panY = 0; this.flip = 1;
    this._setMode('orbit');
  };

  Viewer.prototype._setMode = function (m) {
    this.mode = m;
    if (m === 'xy') { this.yaw = 0; this.pitch = 0; }
    if (m === 'xz') { this.yaw = 0; this.pitch = Math.PI / 2; }
    if (m === 'yz') { this.yaw = Math.PI / 2; this.pitch = 0; }
    this.host.querySelectorAll('[data-v]').forEach(function (b) { b.classList.toggle('on', b.dataset.v === m); });
    this.draw();
  };

  Viewer.prototype._bind = function () {
    var self = this, cv = this.canvas, drag = null;
    this.host.querySelector('.vbar').addEventListener('click', function (e) {
      var t = e.target;
      if (t.dataset.v) self._setMode(t.dataset.v);
      else if (t.dataset.a === 'flip') { self.flip *= -1; self.draw(); }
      else if (t.dataset.a === 'path') { self.showPath = !self.showPath; t.classList.toggle('on'); self.draw(); }
      else if (t.dataset.a === 'cams') { self.showCams = !self.showCams; t.classList.toggle('on'); self.draw(); }
      else if (t.dataset.a === 'reset') self.reset();
    });
    this.host.querySelector('[data-a=size]').addEventListener('input', function (e) {
      self.size = +e.target.value; self.draw();
    });
    cv.addEventListener('pointerdown', function (e) {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 };
    });
    cv.addEventListener('pointermove', function (e) {
      if (!drag) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) { self.panX += dx; self.panY += dy; }
      else {
        self.yaw += dx * 0.008; self.pitch = Math.max(-1.5708, Math.min(1.5708, self.pitch + dy * 0.008));
        if (self.mode !== 'orbit') { self.mode = 'orbit'; self.host.querySelectorAll('[data-v]').forEach(function (b) { b.classList.toggle('on', b.dataset.v === 'orbit'); }); }
      }
      self._motion(); self.draw();
    });
    cv.addEventListener('pointerup', function () { drag = null; });
    cv.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    cv.addEventListener('wheel', function (e) {
      e.preventDefault();
      self.zoom = Math.max(0.1, Math.min(60, self.zoom * Math.exp(-e.deltaY * 0.0012)));
      self._motion(); self.draw();
    }, { passive: false });
  };

  Viewer.prototype._resize = function () {
    var r = this.canvas.getBoundingClientRect(), dpr = Math.min(2, global.devicePixelRatio || 1);
    var w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w; this.canvas.height = h;
      this.img = this.ctx.createImageData(w, h);
      this.buf32 = new Uint32Array(this.img.data.buffer);
      this.depth = new Float32Array(w * h);
      this.draw();
    }
  };

  Viewer.prototype.draw = function () {
    var self = this;
    if (this._raf) return;
    this._raf = requestAnimationFrame(function () { self._raf = 0; self._render(); });
  };

  // Returns projector (world point -> [sx, sy, depth]) for the current camera.
  Viewer.prototype._projector = function () {
    var w = this.canvas.width, h = this.canvas.height, dpr = w / this.canvas.getBoundingClientRect().width || 1;
    var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    var scale = Math.min(w, h) * 0.45 / this.r * this.zoom;
    var ortho = this.mode !== 'orbit', cx = this.c[0], cyy = this.c[1], cz = this.c[2], f = this.flip;
    var ox = w / 2 + this.panX * dpr, oy = h / 2 + this.panY * dpr, dist = this.r * 3;
    return function (x, y, z, out) {
      x -= cx; y = (y - cyy) * f; z = (z - cz) * f;
      var x1 = cy * x + sy * z, z1 = -sy * x + cy * z;           // yaw about Y
      var y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;          // pitch about X
      var k = ortho ? 1 : dist / Math.max(0.05 * dist, dist + z2);
      out[0] = ox + x1 * scale * k; out[1] = oy + y2 * scale * k; out[2] = z2; out[3] = k;
    };
  };

  Viewer.prototype._render = function () {
    if (!this.img) return;
    var w = this.canvas.width, h = this.canvas.height, ctx = this.ctx;
    var buf = this.buf32, depth = this.depth;
    buf.fill(0xff0c0907); // ABGR for #07090c
    depth.fill(1e30);
    var out = [0, 0, 0, 1];
    if (this.scene) {
      var dpr = w / this.canvas.getBoundingClientRect().width || 1;
      // level of detail: while the user drags/zooms draw at most ~40k points, full set when idle
      var stride = this.moving ? Math.max(1, Math.ceil(this.n / 40000)) : 1;
      var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      var f = this.flip, ortho = this.mode !== 'orbit';
      var scale = Math.min(w, h) * 0.45 / this.r * this.zoom;
      var ox = w / 2 + this.panX * dpr, oy = h / 2 + this.panY * dpr, dist = this.r * 3, dmin = 0.05 * dist;
      var cx = this.c[0], cyy = this.c[1], cz = this.c[2];
      var pos = this.pos, col = this.col, n = this.n;
      var s = Math.max(1, Math.round(this.size * dpr));
      var cs = cy, ss = sy, a1 = ss * f, a2 = cs * f, b1 = cp * f, b2 = sp * f;
      for (var i = 0; i < n; i += stride) {
        var dx = pos[3 * i] - cx, dy = pos[3 * i + 1] - cyy, dz = pos[3 * i + 2] - cz;
        var x1 = cs * dx + a1 * dz, z1 = -ss * dx + a2 * dz;
        var y2 = b1 * dy - sp * z1, z2 = b2 * dy + cp * z1;
        var k = ortho ? 1 : dist / (dist + z2 > dmin ? dist + z2 : dmin);
        var x = (ox + x1 * scale * k) | 0, y = (oy + y2 * scale * k) | 0;
        if (x < 0 || y < 0 || x >= w - s || y >= h - s) continue;
        var c = 0xff000000 | (col[3 * i + 2] << 16) | (col[3 * i + 1] << 8) | col[3 * i];
        for (var yy = 0; yy < s; yy++) {
          var row = (y + yy) * w + x;
          for (var xx = 0; xx < s; xx++) {
            if (z2 < depth[row + xx]) { depth[row + xx] = z2; buf[row + xx] = c; }
          }
        }
      }
    }
    ctx.putImageData(this.img, 0, 0);
    if (this.scene) this._overlay(ctx, this._projector(), out);
    this._axes(ctx);
  };

  // Mark the view as "moving" (cheap LOD) and schedule one full-quality redraw when input stops.
  Viewer.prototype._motion = function () {
    var self = this;
    this.moving = true;
    clearTimeout(this._idle);
    this._idle = setTimeout(function () { self.moving = false; self.draw(); }, 140);
  };

  Viewer.prototype._overlay = function (ctx, proj, out) {
    var t = this.traj, dpr = this.canvas.width / this.canvas.getBoundingClientRect().width || 1;
    if (this.showPath && t.length > 1) {
      ctx.lineWidth = 2 * dpr; ctx.strokeStyle = '#ffb454'; ctx.beginPath();
      for (var i = 0; i < t.length; i++) {
        var p = t[i].center; proj(p[0], p[1], p[2], out);
        if (i) ctx.lineTo(out[0], out[1]); else ctx.moveTo(out[0], out[1]);
      }
      ctx.stroke();
    }
    if (this.showCams) {
      var len = this.r * 0.06, step = Math.max(1, Math.floor(t.length / 60));
      ctx.strokeStyle = '#6cb6ff'; ctx.lineWidth = 1.5 * dpr;
      for (var j = 0; j < t.length; j += step) {
        var c = t[j].center, f = t[j].forward, a = [0, 0, 0, 0];
        proj(c[0], c[1], c[2], out); a[0] = out[0]; a[1] = out[1];
        proj(c[0] + f[0] * len, c[1] + f[1] * len, c[2] + f[2] * len, out);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(out[0], out[1]); ctx.stroke();
        ctx.fillStyle = '#6cb6ff'; ctx.fillRect(a[0] - 2 * dpr, a[1] - 2 * dpr, 4 * dpr, 4 * dpr);
      }
      if (t.length) { // start / end markers
        proj(t[0].center[0], t[0].center[1], t[0].center[2], out);
        ctx.fillStyle = '#45d3b0'; ctx.beginPath(); ctx.arc(out[0], out[1], 6 * dpr, 0, 6.3); ctx.fill();
        var e = t[t.length - 1].center; proj(e[0], e[1], e[2], out);
        ctx.fillStyle = '#ff6b6b'; ctx.beginPath(); ctx.arc(out[0], out[1], 6 * dpr, 0, 6.3); ctx.fill();
      }
    }
  };

  Viewer.prototype._axes = function (ctx) {
    var dpr = this.canvas.width / this.canvas.getBoundingClientRect().width || 1;
    var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    var ox = 40 * dpr, oy = this.canvas.height - 40 * dpr, L = 28 * dpr;
    var axes = [['X', [1, 0, 0], '#ff6b6b'], ['Y', [0, this.flip, 0], '#45d3b0'], ['Z', [0, 0, this.flip], '#6cb6ff']];
    ctx.font = (11 * dpr) + 'px sans-serif'; ctx.lineWidth = 2 * dpr;
    axes.forEach(function (a) {
      var x = a[1][0], y = a[1][1], z = a[1][2];
      var x1 = cy * x + sy * z, z1 = -sy * x + cy * z, y2 = cp * y - sp * z1;
      ctx.strokeStyle = ctx.fillStyle = a[2];
      ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + x1 * L, oy + y2 * L); ctx.stroke();
      ctx.fillText(a[0], ox + x1 * (L + 6 * dpr) - 3 * dpr, oy + y2 * (L + 6 * dpr) + 4 * dpr);
    });
  };

  global.Spatial3DViewer = Viewer;
})(window);
