'use strict';
/* Liftoff (Steam FPV simulator) data: import saved replays, enable UDP telemetry, record live sessions. */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  async function api(path, opts) {
    const r = await fetch('/api' + path, opts);
    if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail || d; } catch (e) { } throw new Error(d); }
    return r.json();
  }
  const post = (p, body) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  let poll = 0, status = null;

  async function render() {
    const box = $('#loPanel'); if (!box) return;
    try { status = await api('/liftoff/status'); } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
    const cfg = status.config, rec = status.recorder, live = rec && (rec.running || rec.stop_reason) && !rec.finished;
    box.innerHTML = `
      <p class="hint">${status.found ? `Liftoff data folder: <code>${esc(status.data_dir)}</code> · ${status.replays} saved replay(s).` : `Liftoff's data folder was not found at <code>${esc(status.data_dir)}</code>. Start Liftoff once, or import replay XML files from another PC.`}</p>
      <div class="lgrid">
        <div class="lcard">
          <h4>1 · Replays Liftoff already saved</h4>
          <p class="hint">Liftoff stores replays of races, free flight and stunt runs (position, attitude and all four sticks at ~10 Hz). Importing reads them; your files are never changed.</p>
          <div id="loReplays" class="flights"><p class="hint">Loading…</p></div>
          <div class="row"><button class="primary" id="loImport">Import selected</button><span id="loImpMsg" class="hint"></span></div>
        </div>
        <div class="lcard">
          <h4>2 · Live telemetry recording</h4>
          <p class="hint">Liftoff streams telemetry (timestamp, position, attitude, velocity, gyro, sticks, battery, motor RPM) to this app over UDP on your own PC once <code>${esc(liftoff_cfg_name())}</code> exists in its data folder. Liftoff re-reads it when you reset the drone.</p>
          <p>Telemetry config: ${cfg ? `<b class="ok">installed</b> → <code>${esc(cfg.EndPoint || '')}</code>` : '<b>not installed</b>'}
            ${status.config_state && status.config_state.changed_since_install ? ' · <span class="err">edited outside the app since installing</span>' : ''}
            ${status.config_state && status.config_state.previous_backup ? ' · your previous config is saved and will be restored on removal' : ''}</p>
          <div class="row">
            <label class="inl">UDP port <input id="loPort" type="number" min="1024" max="65535" value="${cfg && cfg.EndPoint ? esc(cfg.EndPoint.split(':').pop()) : 9001}" style="width:90px"></label>
            <button class="ghost" id="loCfg" ${status.found ? '' : 'disabled'}>${cfg ? 'Re-write config' : 'Enable telemetry in Liftoff'}</button>
            ${cfg ? '<button class="ghost danger" id="loCfgDel">Remove config</button>' : ''}
          </div>
          <div class="row">
            <label class="inl">Session name <input id="loName" type="text" maxlength="60" placeholder="auto"></label>
            <label class="chk"><input type="checkbox" id="loVideo" ${status.ffmpeg ? '' : 'disabled'}> Capture the Liftoff window as video</label>
          </div>
          <div class="row">
            ${live ? '<button class="primary" id="loStop">Stop &amp; save session</button>' : '<button class="primary" id="loStart">Start recording</button>'}
          </div>
          <p class="hint" id="loLive">${live ? liveText(rec) : 'Start recording, then fly in Liftoff. Packets only arrive while a drone is in the air or on the pad.'}</p>
        </div>
      </div>`;
    bind();
    loadReplays();
    clearInterval(poll);
    if (live) poll = setInterval(async () => { try { const s = await api('/liftoff/status'); if (s.recorder) $('#loLive').innerHTML = liveText(s.recorder); } catch (e) { } }, 1000);
  }
  const liftoff_cfg_name = () => 'TelemetryConfiguration.json';
  function liveText(r) {
    const age = r.last_packet_age_s;
    return `<b>● recording</b> · ${r.packets.toLocaleString()} packets · ${r.rate_hz} Hz · ${r.seconds}s` +
      (r.packets === 0 ? ' · <span class="err">no packets yet — is Liftoff in flight and the config installed?</span>' : age > 2 ? ` · last packet ${age}s ago` : '') +
      (r.errors ? ` · <span class="err">${r.errors} unparsable packets (${esc(r.last_error)})</span>` : '') +
      (r.video ? ' · capturing window' + (r.video_encoder ? ' (' + esc(r.video_encoder) + ')' : '') : r.video_error ? ` · <span class="err">${esc(r.video_error)}</span>` : '') +
      (r.spool_bytes ? ` · ${(r.spool_bytes / 1048576).toFixed(1)} MB on disk` : '') +
      (r.stop_reason ? ` · <span class="err">${esc(r.stop_reason)}</span> — press Stop &amp; save to keep what was recorded` : '');
  }

  async function loadReplays() {
    const box = $('#loReplays'); if (!box) return;
    let list = []; try { list = await api('/liftoff/replays'); } catch (e) { box.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
    if (!list.length) { box.innerHTML = '<p class="hint">No replays found.</p>'; return; }
    box.innerHTML = list.map(r => r.error ? `<div class="frow"><b>${esc(r.file)}</b><small class="err">${esc(r.error)}</small></div>` :
      `<label class="frow chk"><input type="checkbox" value="${esc(r.rel)}" ${r.imported_flight ? '' : 'checked'}>
        <b>${esc(r.name)}</b><small>${esc(r.gamemode)} · ${esc(r.environment)} · ${Math.round(r.total_time_s)} s · ${esc(r.drone || '')}${r.lap_times.length ? ' · ' + r.lap_times.length + ' laps' : ''}${r.crashed ? ' · crashed' : ''}${r.imported_flight ? ' · <b>imported</b>' : ''}${r.layout !== 'POSITION_STICKS' ? ' · <span class="err">unsupported layout ' + esc(r.layout) + '</span>' : ''}</small></label>`).join('');
  }

  function bind() {
    const imp = $('#loImport');
    if (imp) imp.onclick = async () => {
      const files = [...document.querySelectorAll('#loReplays input:checked')].map(i => i.value);
      if (!files.length) { $('#loImpMsg').textContent = 'Nothing selected.'; return; }
      imp.disabled = true; $('#loImpMsg').textContent = 'Importing…';
      try {
        const r = await post('/liftoff/replays/import', { files });
        $('#loImpMsg').textContent = `${r.imported.length} imported${r.errors.length ? ', ' + r.errors.length + ' failed: ' + r.errors.map(e => e.file + ' (' + e.error + ')').join('; ') : ''}.`;
        loadReplays(); if (window.Spatial3DFlights) window.Spatial3DFlights.refresh();
      } catch (e) { $('#loImpMsg').textContent = e.message; }
      imp.disabled = false;
    };
    const cfg = $('#loCfg');
    if (cfg) cfg.onclick = async () => {
      const port = +$('#loPort').value;
      if (!confirm(`Write ${liftoff_cfg_name()} into Liftoff's data folder?\n\n${status.data_dir}\n\nLiftoff will then stream flight telemetry to 127.0.0.1:${port} (this PC only). An existing file is backed up first. You can remove it again here.`)) return;
      try { const r = await post('/liftoff/config', { port }); alert('Telemetry config written to\n' + r.path + (r.backup ? '\n\nPrevious file backed up to\n' + r.backup : '') + '\n\nRestart Liftoff or reset the drone so it picks it up.'); render(); } catch (e) { alert(e.message); }
    };
    const del = $('#loCfgDel');
    if (del) del.onclick = async () => {
      if (!confirm('Remove the telemetry config from Liftoff? If you had your own config before, it is put back.')) return;
      try {
        let r = await api('/liftoff/config', { method: 'DELETE' });
        if (!r.removed && r.reason && /changed outside|did not install/.test(r.reason) && confirm(r.reason + '\n\nRemove it anyway?'))
          r = await api('/liftoff/config?force=true', { method: 'DELETE' });
        alert(r.removed ? (r.restored ? 'Removed. Your previous Liftoff config was restored.' : 'Removed. Liftoff has no telemetry config now.') : (r.reason || 'Nothing removed.'));
      } catch (e) { alert(e.message); }
      render();
    };
    const start = $('#loStart');
    if (start) start.onclick = async () => {
      try { await post('/liftoff/record/start', { port: +$('#loPort').value, capture_video: $('#loVideo').checked, name: $('#loName').value }); render(); }
      catch (e) { $('#loLive').innerHTML = `<span class="err">${esc(e.message)}</span>`; }
    };
    const stop = $('#loStop');
    if (stop) stop.onclick = async () => {
      stop.disabled = true;
      try {
        const r = await post('/liftoff/record/stop');
        clearInterval(poll); await render();
        $('#loLive').innerHTML = r.saved ? `Saved “${esc(r.flight.name)}” — ${r.flight.summary.duration_s}s, ${r.status.packets} packets${r.flight.has_video ? ', video' : ''}.` : `<span class="err">Not saved: ${esc(r.reason)}</span>`;
        if (window.Spatial3DFlights) window.Spatial3DFlights.refresh();
      } catch (e) { stop.disabled = false; $('#loLive').innerHTML = `<span class="err">${esc(e.message)}</span>`; }
    };
  }

  window.addEventListener('spatial3d:view', e => { if (e.detail === 'fly') render(); else clearInterval(poll); });
  window.Spatial3DLiftoff = { render };
})();
