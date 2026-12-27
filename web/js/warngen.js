'use strict';
// WarnGen (arhtmodelviewer/warngen.py): the sidebar tab where warnings, follow-up statements, watches, outlooks and
// discussions are written and issued by hand on the run's storms.  The draft lives in the tab's fields (so it stays
// as it is while other tabs are open); every change asks the server for the product's text, counties, towns, area
// and arrival times (/api/warngen/preview).  The polygon is drawn on the main radar map with the
// map's own tools (S.tool 'wgvertex', 'wgfree', 'wgedit', 'wgstorm'), with undo / redo.  Times are model seconds.
const Warngen = (() => {
  const $ = id => document.getElementById(id);
  const KEY = 'oarht.warngen.draft', SHOW_KEY = 'oarht.warngen.display';
  const DURATIONS = [15, 30, 45, 60, 90, 120];
  const WATCH_PROBS = [['tor1', '1+ tornadoes'], ['tor2', '2+ tornadoes'], ['strong1', '1+ EF2-EF5'], ['viol1', '1+ EF4-EF5'],
    ['wind10', '10+ severe wind'], ['sigwind1', '1+ wind > 65 kt'], ['hail10', '10+ severe hail'], ['sighail1', '1+ hail ≥ 2 in'],
    ['comb6', '6+ combined']];
  // the tags each product may carry: [key, label, choices ([value, label]) | 'bool']
  const TAGS = {
    TOR: [['detect', 'Tornado detection', [['radar indicated', 'Radar indicated'], ['observed', 'Observed']]],
      ['threat', 'Tornado damage threat', [['base', 'Base'], ['considerable', 'Considerable'], ['catastrophic', 'Catastrophic']]],
      ['pds', 'Particularly Dangerous Situation', 'bool'], ['emergency', 'Tornado Emergency', 'bool']],
    SVR: [['threat', 'Damage threat', [['base', 'Base'], ['considerable', 'Considerable'], ['destructive', 'Destructive']]],
      ['tornado_possible', 'Tornado possible', 'bool']],
    FFW: [['detect', 'Detection', [['radar indicated', 'Radar indicated'], ['observed', 'Observed']]],
      ['threat', 'Flash flood damage threat', [['base', 'Base'], ['considerable', 'Considerable'], ['catastrophic', 'Catastrophic']]],
      ['emergency', 'Flash Flood Emergency', 'bool']],
  };
  const DEFAULT_MIN = { TOR: 30, SVR: 45, FFW: 180, SPS: 30, SVS: 30, FFS: 60, TOA: 360, SVA: 360, FFA: 720, OUTLOOK: 720, MCD: 90 };
  const NAME = { TOR: 'Tornado Warning', SVR: 'Severe Thunderstorm Warning', FFW: 'Flash Flood Warning', SPS: 'Special Weather Statement',
    SVS: 'Severe Weather Statement', FFS: 'Flash Flood Statement', TOA: 'Tornado Watch', SVA: 'Severe Thunderstorm Watch',
    FFA: 'Flood Watch', OUTLOOK: 'Convective Outlook', MCD: 'Mesoscale Discussion' };
  const useTool = t => { if (S.tool !== t) setTool(t); };     // setTool toggles: this only switches to t
  const isWarning = p => ['TOR', 'SVR', 'FFW', 'SPS', 'SVS', 'FFS'].includes(p);

  const D = {                         // the draft's state outside the fields
    poly: [], undo: [], redo: [], storm: null, tags: {}, followKind: null,
    text: '', edited: false, pv: null, storms: [], hover: -1, busy: false, timer: 0, seq: 0,
  };
  let show = { fill: 0, thick: 1, labels: true, countdown: true, severity: true };
  let lastLists = '', refreshed = 0, openDetail = null;

  const product = () => $('wgProduct').value;
  const followKind = () => (product() === 'FFS' ? 'FFW' : product() === 'SVS' ? (D.followKind || 'TOR') : product());
  const num = id => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : null; };
  const val = id => $(id).value.trim();

  // ------------------------------------------------------------------ the draft <-> the fields
  function collect() {
    const p = product();
    const d = { product: p, poly: D.poly.map(([x, y]) => [+x.toFixed(3), +y.toFixed(3)]), minutes: num('wgMinutes') || DEFAULT_MIN[p],
      issue_offset_min: num('wgOffset') || 0, headline: val('wgHeadline'), org: val('wgOrg'), office: val('wgOffice'),
      hazard: val('wgHazard'), source: val('wgSource'), impact: val('wgImpact'), actions: val('wgActions'), info: val('wgInfo'),
      counties_text: val('wgCounties'), cities_text: val('wgCities'), loc_text: val('wgLocText'),
      wind_mph: num('wgWind') || 0, hail_in: num('wgHail') || 0, tags: { ...D.tags },
      rain: { fallen: num('wgRainFell') || 0, more: num('wgRainMore') || 0 } };
    if (D.storm) d.storm = { x: D.storm[0], y: D.storm[1], dir: num('wgDir') || 0, mph: num('wgSpeed') || 0 };
    if (p === 'SVS' || p === 'FFS') { d.follow_id = $('wgFollow').value ? +$('wgFollow').value : null; d.action = $('wgAction').value; }
    if (p === 'TOA' || p === 'SVA') {
      const probs = {};
      for (const [k] of WATCH_PROBS) { const v = num('wgP_' + k); if (v !== null) probs[k] = v; }
      d.watch = { pds: $('wgWatchPds').checked, probs };
    }
    if (p === 'OUTLOOK') d.outlook = { risk: $('wgRisk').value, tor: +$('wgOTor').value, wind: +$('wgOWind').value, hail: +$('wgOHail').value,
      sig: { tor: $('wgSigTor').checked, wind: $('wgSigWind').checked, hail: $('wgSigHail').checked } };
    if (p === 'MCD') d.mcd = { concerning: $('wgConcern').value, wp: num('wgWp') || 60 };
    if (D.edited) d.text = $('wgText').value;
    return d;
  }

  function apply(d) {                 // a saved draft or an issued product's fields back into the tab
    const set = (id, v) => { if (v !== undefined && v !== null) $(id).value = v; };
    set('wgProduct', d.product); onProduct(false);
    set('wgMinutes', d.minutes); set('wgOffset', d.issue_offset_min || 0); set('wgHeadline', d.headline); set('wgOrg', d.org);
    set('wgOffice', d.office); set('wgHazard', d.hazard); set('wgSource', d.source); set('wgImpact', d.impact); set('wgActions', d.actions);
    set('wgInfo', d.info); set('wgCounties', d.counties_text); set('wgCities', d.cities_text); set('wgLocText', d.loc_text);
    set('wgWind', d.wind_mph); set('wgHail', d.hail_in);
    if (d.rain) { set('wgRainFell', d.rain.fallen); set('wgRainMore', d.rain.more); }
    D.tags = { ...(d.tags || {}) };
    D.storm = d.storm ? [d.storm.x, d.storm.y] : null;
    if (d.storm) { set('wgDir', d.storm.dir); set('wgSpeed', d.storm.mph); }
    if (d.watch) { $('wgWatchPds').checked = !!d.watch.pds; for (const [k] of WATCH_PROBS) set('wgP_' + k, (d.watch.probs || {})[k] ?? ''); }
    if (d.outlook) { set('wgRisk', d.outlook.risk); set('wgOTor', d.outlook.tor); set('wgOWind', d.outlook.wind); set('wgOHail', d.outlook.hail);
      const sg = d.outlook.sig || {}; $('wgSigTor').checked = !!sg.tor; $('wgSigWind').checked = !!sg.wind; $('wgSigHail').checked = !!sg.hail; }
    if (d.mcd) { set('wgConcern', d.mcd.concerning); set('wgWp', d.mcd.wp); }
    setPoly(d.poly || [], false);
    D.edited = false;
    renderTags(); renderDurations(); renderStorm(); schedule();
  }

  // ------------------------------------------------------------------ product, tags, duration
  function onProduct(reset = true) {
    const p = product();
    document.querySelectorAll('#tab-warngen .wg-for').forEach(el => el.classList.toggle('hidden', !el.dataset.for.split(' ').includes(p)));
    $('wgHazardLabel').textContent = p === 'OUTLOOK' || p === 'MCD' ? 'Summary' : p === 'FFA' ? 'What' : 'Hazard';
    $('wgInfoLabel').textContent = p === 'OUTLOOK' || p === 'MCD' ? 'Discussion' : p === 'FFA' ? 'Additional details' : 'Additional information';
    $('wgIssue').textContent = p === 'SVS' || p === 'FFS' ? 'Issue simulated statement' : isWarning(p) ? 'Issue simulated warning' : `Issue simulated ${NAME[p].toLowerCase()}`;
    if (reset) { $('wgMinutes').value = DEFAULT_MIN[p]; D.tags = {}; D.edited = false; }
    if (p === 'SVS' || p === 'FFS') fillFollow();
    renderTags(); renderDurations(); schedule();
  }

  function renderTags() {
    const kind = followKind(), spec = TAGS[kind];
    if (!spec || (product() === 'SVS' || product() === 'FFS') && $('wgAction').value === 'CAN') {
      setHTML('wgTags', `<p class="hint">${spec ? 'A cancellation carries no tags.' : 'This product has no severity tags.'}</p>`);
      renderBadges(); return;
    }
    const tg = D.tags;
    setHTML('wgTags', spec.map(([k, label, ch]) => ch === 'bool'
      ? `<label class="chk wg-tagchk${k === 'emergency' ? ' wg-emerg' : ''}"><input type="checkbox" data-tag="${k}"${tg[k] ? ' checked' : ''}> ${label}</label>`
      : `<div class="wg-taggroup"><span>${label}</span><div class="wg-seg">${ch.map(([v, l]) =>
        `<button type="button" data-tag="${k}" data-v="${v}" class="${(tg[k] || ch[0][0]) === v ? 'on' : ''}">${l}</button>`).join('')}</div></div>`).join(''));
    renderBadges();
  }

  // the tags made consistent here too (the server does it again): emergency -> catastrophic + observed + PDS, ...
  function fixTags(changed) {
    const t = D.tags, k = followKind(), notes = [];
    if (k === 'TOR') {
      t.detect = t.detect || 'radar indicated'; t.threat = t.threat || 'base';
      if (changed === 'emergency' && !t.emergency && t.threat === 'catastrophic') t.threat = 'considerable';
      if (changed === 'threat' && t.threat !== 'catastrophic' && t.emergency) t.emergency = false;
      if (changed === 'pds' && !t.pds && t.threat !== 'base') { t.threat = 'base'; t.emergency = false; }
      if (changed === 'threat' && t.threat === 'base') t.pds = false;
      if (changed === 'detect' && t.detect !== 'observed' && t.emergency) { t.emergency = false; t.threat = 'considerable'; notes.push('A Tornado Emergency needs an observed tornado: emergency removed'); }
      if (t.emergency) { if (t.threat !== 'catastrophic') notes.push('Tornado Emergency: damage threat set to CATASTROPHIC'); t.threat = 'catastrophic'; }
      if (t.threat === 'catastrophic') { t.emergency = true; if (t.detect !== 'observed') notes.push('Tornado Emergency: detection set to OBSERVED'); t.detect = 'observed'; t.pds = true; }
      if (t.pds && t.threat === 'base') { t.threat = 'considerable'; notes.push('PDS: damage threat set to CONSIDERABLE'); }
    } else if (k === 'FFW') {
      t.detect = t.detect || 'radar indicated'; t.threat = t.threat || 'base';
      if (changed === 'threat' && t.threat !== 'catastrophic') t.emergency = false;
      if (changed === 'emergency' && !t.emergency && t.threat === 'catastrophic') t.threat = 'considerable';
      if (t.emergency) t.threat = 'catastrophic';
      if (t.threat === 'catastrophic') t.emergency = true;
    } else if (k === 'SVR') {
      t.threat = t.threat || 'base';
      const lim = { considerable: [70, 1.75], destructive: [80, 2.75] }[t.threat];
      if (lim && (num('wgWind') || 0) < lim[0] && (num('wgHail') || 0) < lim[1]) notes.push(`${t.threat.toUpperCase()} needs ${lim[0]}+ mph or ${lim[1]}+ in hail`);
    }
    setHTML('wgTagNotes', notes.map(n => `<li>${esc(n)}</li>`).join(''));
  }

  function renderBadges() {
    const k = followKind(), t = D.tags, b = [];
    if (k === 'TOR') {
      b.push([t.detect === 'observed' ? 'OBSERVED' : 'RADAR INDICATED', 'tor']);
      if (t.threat && t.threat !== 'base') b.push([t.threat.toUpperCase(), t.threat === 'catastrophic' ? 'emerg' : 'pds']);
      if (t.pds) b.push(['PDS', 'pds']);
      if (t.emergency) b.push(['TORNADO EMERGENCY', 'emerg']);
    } else if (k === 'SVR') {
      b.push([(t.threat && t.threat !== 'base' ? t.threat : 'base').toUpperCase(), t.threat === 'destructive' ? 'pds' : 'svr']);
      if (t.tornado_possible) b.push(['TORNADO POSSIBLE', 'tor']);
    } else if (k === 'FFW') {
      b.push([t.detect === 'observed' ? 'OBSERVED' : 'RADAR INDICATED', 'ffw']);
      if (t.threat && t.threat !== 'base') b.push([t.threat.toUpperCase(), t.threat === 'catastrophic' ? 'emerg' : 'pds']);
      if (t.emergency) b.push(['FLASH FLOOD EMERGENCY', 'emerg']);
    }
    setHTML('wgBadges', b.map(([l, c]) => `<span class="wg-badge wg-b-${c}">${l}</span>`).join(''));
  }

  function renderDurations() {
    const m = num('wgMinutes');
    setHTML('wgDurations', DURATIONS.map(d => `<button type="button" data-min="${d}" class="${m === d ? 'on' : ''}">${d} min</button>`).join('')
      + `<button type="button" data-min="custom" class="${DURATIONS.includes(m) ? '' : 'on'}">Custom</button>`);
    renderTimes();
  }

  // the run's clock: 'HH:MMZ', with 'in 23 min' beside it
  function clock(t) {
    if (!S.run || S.run.start_ms === undefined) return '–';
    const d = new Date(S.run.start_ms + t * 1000);
    return `${String(d.getUTCHours()).padStart(2, '0')}${String(d.getUTCMinutes()).padStart(2, '0')}Z`;
  }
  const left = s => (s <= 0 ? 'ended' : s < 3600 ? `${Math.ceil(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.ceil((s % 3600) / 60)} min`);
  function renderTimes() {
    if (!S.run || S.run.t === undefined) { $('wgIssueAt').textContent = '–'; $('wgExpireAt').textContent = '–'; return; }
    const t0 = S.run.t + (num('wgOffset') || 0) * 60;
    const t1 = D.pv && D.pv.t1 ? D.pv.t1 : t0 + (num('wgMinutes') || 0) * 60;
    $('wgIssueAt').textContent = `${clock(t0)} (simulation time)`;
    $('wgExpireAt').textContent = `${clock(t1)} · ${left(t1 - S.run.t)} from now`;
  }

  // ------------------------------------------------------------------ the storm
  function renderStorm() {
    $('wgLoc').textContent = D.storm ? `${D.storm[0].toFixed(1)}, ${D.storm[1].toFixed(1)} km` + (D.pv && D.pv.auto && D.pv.auto.loc ? ` · ${D.pv.auto.loc}` : '') : 'Not set';
    const html = '<option value="">Pick one…</option>' + D.storms.map((s, i) =>
      `<option value="${i}">Storm ${s.storm}${s.tornado ? ' · TORNADO' : ''} · ${s.gust} mph · ${s.hail.toFixed(2)} in · Vrot ${s.vrot_kt} kt · → ${s.dir}° ${s.mph} mph</option>`).join('');
    const sel = $('wgStormList');
    if (sel._html !== html) { const v = sel.value; setHTML('wgStormList', html); sel._html = html; if (v && +v < D.storms.length) sel.value = v; }
  }
  async function loadStorms() {
    try { D.storms = (await getJSON('/api/warngen/storms')).storms || []; } catch (e) { D.storms = []; }
    renderStorm();
  }
  function useStorm(s) {
    D.storm = [s.x, s.y]; $('wgDir').value = s.dir; $('wgSpeed').value = s.mph;
    if (s.gust) $('wgWind').value = s.gust;
    if (s.hail) $('wgHail').value = s.hail.toFixed(2);
    if (followKind() === 'TOR' && s.observed) { D.tags.detect = 'observed'; renderTags(); }
    renderStorm(); schedule(); map.redraw();
  }

  // ------------------------------------------------------------------ the polygon
  const snap = () => JSON.stringify(D.poly);
  function setPoly(p, record = true) {
    if (record) { D.undo.push(snap()); if (D.undo.length > 100) D.undo.shift(); D.redo = []; }
    D.poly = p.map(q => [q[0], q[1]]);
    $('wgVerts').textContent = D.poly.length;
    schedule(); map.redraw();
  }
  function undo() { if (!D.undo.length) return; D.redo.push(snap()); D.poly = JSON.parse(D.undo.pop()); $('wgVerts').textContent = D.poly.length; schedule(); map.redraw(); }
  function redo() { if (!D.redo.length) return; D.undo.push(snap()); D.poly = JSON.parse(D.redo.pop()); $('wgVerts').textContent = D.poly.length; schedule(); map.redraw(); }

  // Douglas-Peucker down to at most 20 corners (WarnGen's LAT...LON)
  function simplify(pts, most = 20) {
    const dp = (P, tol) => {
      if (P.length < 3) return P;
      const [a, b] = [P[0], P[P.length - 1]];
      let best = -1, at = 0;
      for (let i = 1; i < P.length - 1; i++) {
        const [x, y] = P[i], dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1e-9;
        const d = Math.abs(dy * x - dx * y + b[0] * a[1] - b[1] * a[0]) / L;
        if (d > best) { best = d; at = i; }
      }
      return best > tol ? dp(P.slice(0, at + 1), tol).slice(0, -1).concat(dp(P.slice(at), tol)) : [a, b];
    };
    let tol = 0.3, out = pts;
    for (let k = 0; k < 30; k++) { out = dp(pts.concat([pts[0]]), tol).slice(0, -1); if (out.length <= most) break; tol *= 1.4; }
    return out;
  }

  // a storm-based polygon: narrow behind the storm, the threat width ahead, as far as it goes in the duration
  function autoPolygon() {
    if (!D.storm) { note('Set the storm first: Pick storm on map, or choose one under Storm motion.'); return; }
    const dir = (num('wgDir') || 0) * Math.PI / 180, ux = Math.sin(dir), uy = Math.cos(dir), nx = -uy, ny = ux;
    const kmh = (num('wgSpeed') || 0) * 1.609344, hours = (num('wgMinutes') || 30) / 60, w = (num('wgWidth') || 20) / 2;
    const L = Math.max(kmh * hours + 4, 12), back = Math.max(3, 0.12 * L), [sx, sy] = D.storm;
    const bx = sx - ux * back, by = sy - uy * back, fx = sx + ux * L, fy = sy + uy * L, hb = Math.max(3, w * 0.55);
    setPoly([[bx + nx * hb, by + ny * hb], [fx + nx * w, fy + ny * w], [fx - nx * w, fy - ny * w], [bx - nx * hb, by - ny * hb]]);
    useTool('wgedit');
  }

  // ------------------------------------------------------------------ the map: tools, drawing, editing
  const near = (x, y, px) => { const [a, b] = map.toScreen(x, y); return Math.hypot(a - px[0], b - px[1]); };
  function vertexAt(x, y, r = 9) {
    const p = map.toScreen(x, y);
    let best = -1, bd = r;
    D.poly.forEach(([a, b], i) => { const d = near(a, b, p); if (d <= bd) { bd = d; best = i; } });
    return best;
  }
  function midAt(x, y, r = 8) {
    const p = map.toScreen(x, y);
    for (let i = 0; i < D.poly.length; i++) {
      const a = D.poly[i], b = D.poly[(i + 1) % D.poly.length];
      if (near((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, p) <= r) return i;
    }
    return -1;
  }
  const inside = (P, x, y) => {
    let c = false;
    for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
      const [xi, yi] = P[i], [xj, yj] = P[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) c = !c;
    }
    return c;
  };

  async function click(x, y) {         // a click on the map while a WarnGen tool is out
    if (S.tool === 'wgvertex') { D.poly.length >= 20 ? note('A warning has at most 20 corners: double-click or Enter to finish.') : setPoly(D.poly.concat([[x, y]])); return true; }
    if (S.tool === 'wgstorm') {
      if (!D.storms.length) await loadStorms();
      const s = D.storms.map(s => [Math.hypot(s.x - x, s.y - y), s]).filter(q => q[0] < 25).sort((a, b) => a[0] - b[0])[0];
      if (s) useStorm(s[1]); else { D.storm = [x, y]; renderStorm(); schedule(); }
      useTool('pan'); return true;
    }
    return S.tool === 'wgedit' || S.tool === 'wgfree';
  }
  function dblClick(x, y) {
    if (S.tool === 'wgvertex') { finishVertices(); return true; }
    if (S.tool === 'wgedit') { const i = vertexAt(x, y); if (i >= 0) removeVertex(i); return true; }
    return false;
  }
  function finishVertices() {
    if (D.poly.length >= 3) useTool('wgedit'); else note('Click at least three corners.');
  }
  function removeVertex(i) {
    if (D.poly.length <= 3) { note('A polygon keeps at least three corners.'); return; }
    setPoly(D.poly.filter((_, k) => k !== i));
  }
  // Edit: a press on a corner drags it, on a midpoint adds a corner there and drags it, inside drags the whole polygon
  function press(x, y) {
    if (S.tool !== 'wgedit' || D.poly.length < 3) return null;
    let i = vertexAt(x, y);
    const start = snap();
    if (i < 0) {
      const m = midAt(x, y);
      if (m >= 0) {
        const a = D.poly[m], b = D.poly[(m + 1) % D.poly.length];
        D.poly.splice(m + 1, 0, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]); i = m + 1;
      }
    }
    const done = () => { if (snap() !== start) { D.undo.push(start); D.redo = []; } $('wgVerts').textContent = D.poly.length; schedule(); map.redraw(); };
    if (i >= 0) return { move: (a, b) => { D.poly[i] = [a, b]; map.redraw(); }, end: done };
    if (inside(D.poly, x, y)) {
      const from = D.poly.map(q => q.slice()), [x0, y0] = [x, y];
      return { move: (a, b) => { D.poly = from.map(([p, q]) => [p + a - x0, q + b - y0]); map.redraw(); }, end: done };
    }
    return null;
  }
  const grabbable = (x, y) => S.tool === 'wgedit' && D.poly.length >= 3 && (vertexAt(x, y) >= 0 || midAt(x, y) >= 0 || inside(D.poly, x, y));
  function freehand(path) {
    if (path.length < 3) { note('Draw the outline: hold the mouse and go round the area.'); return; }
    setPoly(simplify(path)); useTool('wgedit');
  }
  function hover(x, y) { if (S.tool === 'wgedit') { const h = vertexAt(x, y); if (h !== D.hover) { D.hover = h; map.redraw(); } } }

  const TOOL_HINTS = {
    wgvertex: 'WarnGen: click each corner of the warning · double-click or Enter to finish · Esc to stop',
    wgfree: 'WarnGen: hold the mouse and draw the warning\'s outline',
    wgedit: 'WarnGen: drag a corner · drag a midpoint to add a corner · drag inside to move it · double-click a corner to remove it · Esc when done',
    wgstorm: 'WarnGen: click a storm (its place and motion fill in), or anywhere to set just the place',
  };

  function draw(g, m) {                // the draft: polygon, its corners and midpoints, the storm
    if (!$('tab-warngen') || (!D.poly.length && !D.storm)) return;
    g.save(); g.lineJoin = 'round'; g.lineCap = 'round';
    const pts = D.poly.map(([x, y]) => m.toScreen(x, y));
    if (pts.length) {
      g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
      if (pts.length >= 3) { g.closePath(); g.fillStyle = 'rgba(255,255,255,.10)'; g.fill(); }
      g.setLineDash([7, 5]); g.lineWidth = 4; g.strokeStyle = 'rgba(0,0,0,.65)'; g.stroke();
      g.lineWidth = 2; g.strokeStyle = '#fff'; g.stroke(); g.setLineDash([]);
      if (S.tool === 'wgedit' && pts.length >= 3) {
        pts.forEach(([x, y], i) => { const [a, b] = pts[(i + 1) % pts.length];
          g.fillStyle = 'rgba(14,165,233,.9)'; g.fillRect((x + a) / 2 - 3.5, (y + b) / 2 - 3.5, 7, 7); });
      }
      pts.forEach(([x, y], i) => {
        const r = i === D.hover ? 7 : 5;
        g.fillStyle = i === D.hover ? '#0ea5e9' : '#fff'; g.strokeStyle = '#000'; g.lineWidth = 1.5;
        g.fillRect(x - r, y - r, 2 * r, 2 * r); g.strokeRect(x - r, y - r, 2 * r, 2 * r);
      });
    }
    if (D.storm) {
      const [x, y] = m.toScreen(D.storm[0], D.storm[1]), dir = (num('wgDir') || 0) * Math.PI / 180;
      g.strokeStyle = '#000'; g.lineWidth = 4; g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke();
      g.strokeStyle = '#f2b84b'; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke();
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + 22 * Math.sin(dir), y - 22 * Math.cos(dir)); g.stroke();
    }
    g.restore();
  }

  // ------------------------------------------------------------------ issued warnings on the map
  // the colour key (Radar tab's pickers) and the severity badge of each code
  const COLOR_KEY = { SPS: 'SPS', SVR: 'SVR', SVRC: 'SVRC', SVRD: 'SVRD', TOR: 'TOR', TORR: 'TORR', TORP: 'TORP', TORE: 'TORE', FFW: 'FFW', FFWC: 'FFW', FFWE: 'FFWE' };
  const SEVERITY = { SVRC: 'CONSIDERABLE', SVRD: 'DESTRUCTIVE', TORR: 'OBSERVED', TORP: 'PDS', TORE: 'EMERGENCY', FFWC: 'CONSIDERABLE', FFWE: 'EMERGENCY' };
  // the severity badge from the warning's own tags (its colour code lumps CONSIDERABLE in with PDS)
  const severityOf = w => {
    const t = w.tags || [];
    if (t.includes('emergency')) return 'EMERGENCY';
    if (t.includes('PDS')) return 'PDS';
    if (t.includes('destructive')) return 'DESTRUCTIVE';
    if (t.includes('catastrophic')) return 'CATASTROPHIC';
    if (t.includes('considerable')) return 'CONSIDERABLE';
    if (t.includes('observed') && w.kind === 'TOR') return 'OBSERVED';
    return w.tags ? '' : SEVERITY[w.code] || '';
  };
  const SHORT = { SPS: 'SPS', SVR: 'SVR', SVRC: 'SVR', SVRD: 'SVR', TOR: 'TOR', TORR: 'TOR', TORP: 'TOR', TORE: 'TOR', FFW: 'FFW', FFWC: 'FFW', FFWE: 'FFW' };
  function drawLabels(g, m, list) {
    if (!show.labels && !show.countdown && !show.severity) return;
    g.save(); g.font = '700 11px Inter, Segoe UI, sans-serif'; g.textBaseline = 'middle';
    for (const w of list) {
      if (!w.active) continue;
      const pts = w.poly.map(([x, y]) => m.toScreen(x, y));
      const top = pts.reduce((a, b) => (b[1] < a[1] ? b : a));
      const cx = pts.reduce((a, b) => a + b[0], 0) / pts.length;
      const parts = [];
      if (show.labels) parts.push(`${SHORT[w.code] || w.kind} #${w.id}${w.manual ? ' · YOURS' : ''}`);
      if (show.countdown && S.run) parts.push(left(w.t1 - S.run.t));
      const sev = show.severity && severityOf(w);
      if (!parts.length && !sev) continue;
      const text = parts.join(' · '), wt = g.measureText(text).width, sw = sev ? g.measureText(sev).width + 12 : 0;
      const x = Math.round(cx - (wt + 12 + sw) / 2), y = Math.round(top[1] - 14);
      const col = S.warnColors[COLOR_KEY[w.code] || w.kind] || '#fff';
      g.fillStyle = 'rgba(8,10,14,.85)'; g.fillRect(x, y - 9, wt + 12, 18);
      g.fillStyle = col; g.fillRect(x, y - 9, 3, 18); g.fillStyle = '#fff'; g.fillText(text, x + 7, y);
      if (sev) {
        const emerg = sev === 'EMERGENCY';
        g.fillStyle = emerg ? '#ff1f4b' : col; g.fillRect(x + wt + 12, y - 9, sw, 18);
        g.fillStyle = emerg ? '#fff' : '#000'; g.fillText(sev, x + wt + 18, y);
      }
    }
    g.restore();
  }
  // flood watches and convective outlooks issued here
  const RISK_COL = { TSTM: '#c1e9c1', MRGL: '#66a366', SLGT: '#ffe066', ENH: '#ffa366', MDT: '#e06666', HIGH: '#ee99ee' };
  function drawProducts(g, m, list) {
    g.save(); g.lineJoin = 'round';
    for (const p of list || []) {
      if (!p.active || !shown(p.kind === 'OUTLOOK' ? 'showOutlook' : 'showFFA')) continue;
      const col = p.kind === 'OUTLOOK' ? RISK_COL[p.risk] || '#ffe066' : '#2e8b57';
      const pts = p.poly.map(([x, y]) => m.toScreen(x, y));
      g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath();
      g.globalAlpha = p.kind === 'OUTLOOK' ? 0.18 : 0.1; g.fillStyle = col; g.fill(); g.globalAlpha = 1;
      g.setLineDash(p.kind === 'FFA' ? [10, 4] : []); g.lineWidth = 2; g.strokeStyle = col; g.stroke(); g.setLineDash([]);
      if (shown('showProdLabels')) {
        const cx = pts.reduce((a, q) => a + q[0], 0) / pts.length, cy = pts.reduce((a, q) => a + q[1], 0) / pts.length;
        const t = p.kind === 'OUTLOOK' ? `${p.risk} RISK` : 'FLOOD WATCH';
        g.font = '700 11px Inter, Segoe UI, sans-serif'; const w = g.measureText(t).width + 12;
        g.fillStyle = 'rgba(8,10,14,.85)'; g.fillRect(cx - w / 2, cy - 9, w, 18); g.fillStyle = col; g.fillText(t, cx - w / 2 + 6, cy + 4);
      }
    }
    g.restore();
  }
  const warningAt = (x, y) => {      // the most severe active warning under a click
    const order = { FFW: 0, SPS: 1, SVR: 2, TOR: 3 };
    return ((S.run && S.run.warnings) || []).filter(w => w.active && shown('show' + w.kind) && inside(w.poly, x, y)).sort((a, b) => order[b.kind] - order[a.kind])[0] || null;
  };

  // ------------------------------------------------------------------ preview
  function schedule() { clearTimeout(D.timer); D.timer = setTimeout(preview, 250); }
  async function preview() {
    const has = S.run && S.run.t !== undefined;
    $('wgNoRun').classList.toggle('hidden', !!has);
    renderTimes();
    if (!has) return;
    const seq = ++D.seq;
    let pv;
    try { pv = await getJSON('/api/warngen/preview', { draft: collect() }); }
    catch (e) { pv = { errors: [e.message], warnings: [], text: '' }; }
    if (seq !== D.seq) return;                       // a newer edit has its own on the way
    D.pv = pv;
    $('wgEvent').textContent = pv.event || '–';
    $('wgArea').textContent = pv.area_km2 ? `${pv.area_km2.toLocaleString()} km² (${Math.round(pv.area_km2 * 0.386).toLocaleString()} mi²)` : '–';
    $('wgCountyList').textContent = (pv.counties || []).join(', ') || '–';
    $('wgCityList').textContent = (pv.cities || []).join(', ') || '–';
    $('wgArrivals').textContent = (pv.arrivals || []).map(a => `${a.name} ${clock(pv.t0 + a.min * 60)} (+${Math.round(a.min)} min)`).join(' · ') || '–';
    const auto = pv.auto || {};
    for (const [id, k] of [['wgHazard', 'hazard'], ['wgSource', 'source'], ['wgImpact', 'impact'], ['wgActions', 'actions'], ['wgLocText', 'loc']])
      $(id).placeholder = auto[k] ? `Automatic: ${auto[k]}` : 'Automatic';
    setHTML('wgProblems', (pv.errors || []).map(e => `<li class="err">${esc(e)}</li>`).join('') + (pv.warnings || []).map(e => `<li>${esc(e)}</li>`).join(''));
    if (!D.edited) $('wgText').value = pv.text || '';
    $('wgTextState').textContent = D.edited ? 'Edited by hand: Generate warning writes it again from the fields' : 'Updates as you edit';
    renderTimes(); renderStorm(); map.redraw();
  }

  function note(msg) { $('wgIssueNote').textContent = msg; }

  async function issue() {
    if (D.busy) return;
    const d = collect();
    D.busy = true;
    try {
      let r = await fetch('/api/warngen/issue', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ draft: d }) });
      let j = await r.json();
      if (r.status === 422 && (j.problems || []).every(p => p.startsWith('Confirm: '))) {
        if (!confirm('Issue it anyway?\n\n' + j.problems.map(p => '• ' + p.slice(9)).join('\n'))) return;
        r = await fetch('/api/warngen/issue', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ draft: d, force: true }) });
        j = await r.json();
      }
      if (!r.ok) { alert('Not issued:\n\n' + (j.problems || [j.error]).map(p => '• ' + p).join('\n')); return; }
      note(`Issued ${j.event || ''}${j.code ? ' (' + j.code + ')' : ''} at ${clock(S.run.t)}.`);
      setPoly([], false); D.undo = []; D.redo = []; D.edited = false; D.tags = {};
      if (S.tool.startsWith('wg')) setTool('pan');
      if (product() === 'SVS' || product() === 'FFS') { $('wgProduct').value = followKind(); onProduct(); }
      lastLists = ''; schedule();
    } catch (e) { alert('Not issued: ' + e.message); }
    finally { D.busy = false; }
  }

  async function copyText() {
    let t = $('wgText').value;
    if (!t.trim()) { note('Nothing to copy yet.'); return; }
    const mark = '...SIMULATED PRODUCT FROM OARHT - NOT AN OFFICIAL NATIONAL WEATHER SERVICE PRODUCT...';
    if (!t.includes(mark)) t = `${mark}\n\n${t}\n\n${mark}`;
    try { await navigator.clipboard.writeText(t); note('Copied (marked as a simulated product).'); }
    catch (e) { $('wgText').select(); document.execCommand('copy'); note('Copied.'); }
  }

  function resetDraft(all) {
    const p = product();
    for (const id of ['wgHeadline', 'wgOrg', 'wgOffice', 'wgHazard', 'wgSource', 'wgImpact', 'wgActions', 'wgInfo', 'wgCounties', 'wgCities', 'wgLocText'])
      $(id).value = '';
    $('wgMinutes').value = DEFAULT_MIN[p]; $('wgOffset').value = 0; D.tags = {}; D.edited = false;
    for (const [k] of WATCH_PROBS) $('wgP_' + k).value = '';
    if (all) { setPoly([], true); D.storm = null; }
    renderTags(); renderDurations(); renderStorm(); schedule(); map.redraw();
  }

  // ------------------------------------------------------------------ active and automatic warnings
  function fillFollow() {
    const want = product() === 'FFS' ? ['FFW'] : ['TOR', 'SVR'];
    const list = ((S.run && S.run.warnings) || []).filter(w => w.manual && w.active && want.includes(w.kind));
    const cur = $('wgFollow').value;
    setHTML('wgFollow', list.length ? list.map(w => `<option value="${w.id}">${w.code} #${w.id} · ${left(w.t1 - S.run.t)} left</option>`).join('')
      : '<option value="">No active warning of yours to follow</option>');
    if (list.some(w => String(w.id) === cur)) $('wgFollow').value = cur;
    const w = list.find(q => String(q.id) === $('wgFollow').value);
    D.followKind = w ? w.kind : (want[0]);
  }

  function row(w, kind, auto) {
    const code = w.code || w.kind, col = S.warnColors[COLOR_KEY[code]] || (kind === 'watch' ? '#ff3030' : kind === 'mcd' ? '#e8c36a' : '#2e8b57');
    const name = kind === 'warning' ? `${code} #${w.id}` : kind === 'watch' ? `${w.short || 'WATCH'} ${w.id}` : kind === 'mcd' ? `MD ${String(w.id).padStart(4, '0')}`
      : `${w.kind === 'OUTLOOK' ? w.risk + ' outlook' : 'Flood watch'} #${w.id}`;
    const sev = kind === 'warning' ? severityOf(w) : '';
    const acts = auto ? `<button data-wg="zoom" data-kind="${kind}" data-id="${w.id}">Zoom</button>`
      : kind === 'warning' ? `<button data-wg="update" data-id="${w.id}" title="A follow-up statement (CON): new storm place, tags or a trimmed polygon">Update</button>
        <button data-wg="extend" data-id="${w.id}" title="A follow-up statement extending it (EXT)">Extend</button>
        <button data-wg="edit" data-id="${w.id}" title="Load its polygon into the editor for a follow-up">Edit polygon</button>
        ${w.kind === 'SVR' ? `<button data-wg="upgrade" data-id="${w.id}" title="A new Tornado Warning on its storm">Upgrade to TOR</button>` : ''}
        <button data-wg="cancel" data-kind="warning" data-id="${w.id}" title="A follow-up statement cancelling it (CAN)">Cancel</button>`
        : `<button data-wg="cancel" data-kind="${kind}" data-id="${w.id}">Cancel</button>`;
    return `<div class="wg-item" style="--wc:${col}">
      <div class="wg-item-head"><b>${esc(name)}</b>${sev ? `<span class="wg-badge wg-b-${sev === 'EMERGENCY' ? 'emerg' : 'pds'}">${sev}</span>` : ''}
        <span class="grow"></span><span class="wg-left">${left(w.t1 - S.run.t)}</span></div>
      <div class="wg-item-meta">${esc(w.event || w.hazard || w.name || '')}</div>
      <div class="wg-item-btns"><button data-wg="details" data-kind="${kind}" data-id="${w.id}">Details</button>${acts}</div></div>`;
  }

  function renderLists(force) {
    if (!S.run || !S.run.warnings) return;
    const run = S.run;
    const mine = [...run.warnings.filter(w => w.manual && w.active).map(w => ['warning', w]),
      ...(run.watches || []).filter(w => w.manual && w.active).map(w => ['watch', w]), ...(run.mcds || []).filter(w => w.manual && w.active).map(w => ['mcd', w]),
      ...(run.wg_products || []).filter(w => w.active).map(w => ['product', w])];
    const auto = run.warnings.filter(w => !w.manual && w.active);
    const key = JSON.stringify([mine.map(([k, w]) => [k, w.id, w.code, w.t1]), auto.map(w => [w.id, w.code, w.t1]), Math.floor(run.t / 30)]);
    if (!force && key === lastLists) return;
    lastLists = key;
    setHTML('wgActive', mine.length ? mine.map(([k, w]) => row(w, k, false)).join('') : '<p class="hint">None in effect.</p>');
    setHTML('wgAutoList', auto.length ? auto.map(w => row(w, 'warning', true)).join('') : '<p class="hint">None in effect.</p>');
    if (product() === 'SVS' || product() === 'FFS') fillFollow();
  }

  async function details(kind, id, where, refresh = false) {
    let d;
    try { d = await getJSON(`/api/warngen/details?kind=${kind}&id=${id}`); } catch (e) { setHTML(where, `<p class="hint">${esc(e.message)}</p>`); return; }
    if (refresh && (!openDetail || openDetail.id !== id || openDetail.kind !== kind)) return;   // closed meanwhile
    const keep = refresh && openDetail ? openDetail : null;
    openDetail = { kind, id, where, at: keep ? keep.at : Date.now(), ver: keep ? keep.ver : null };
    const row2 = (k, v) => (v || v === 0 ? `<div class="wg-kv wg-wrap"><span>${k}</span><b>${esc(String(v))}</b></div>` : '');
    const hist = (d.history || []).map((h, i) => `<button class="wg-ver" data-ver="${i}">v${h.v} ${esc(h.action)} · ${clock(h.t)}</button>`).join('');
    setHTML(where, `<div class="wg-detail">
      <div class="wg-item-head"><b>${esc(d.product)}</b><span class="grow"></span><button data-wg="close">✕</button></div>
      ${d.manual ? '<span class="wg-badge wg-b-you">ISSUED BY YOU · SIMULATED</span>' : '<span class="wg-badge wg-b-auto">AUTOMATIC · SIMULATED · READ-ONLY</span>'}
      ${row2('Event', d.event)}${row2('Office', d.office || d.org)}${row2('Status', d.status)}
      ${row2('Issued', clock(d.t0))}${row2('Expires', clock(d.t1))}${row2('Remaining', d.remaining ? left(d.remaining) : '')}
      ${row2('Counties', (d.counties || []).join(', '))}${row2('Hazard', d.hazard)}${row2('Source', d.source)}${row2('Impact', d.impact)}
      ${row2('Damage threat', d.threat)}${row2('Detection', d.kind === 'warning' ? d.detection : '')}${row2('Tags', (d.tags || []).join(', '))}
      ${row2('Last refresh', new Date().toLocaleTimeString())}
      <div class="wg-btns"><button data-wg="zoom" data-kind="${kind}" data-id="${id}">Zoom to polygon</button>
        <button data-wg="copydetail">Copy full text</button></div>
      ${hist ? `<p class="wg-sub">${d.manual ? 'Versions' : 'Its versions and the warnings it replaced'}</p><div class="wg-vers">${hist}</div>` : ''}
      <pre class="wg-pre">${esc(d.text || '')}</pre></div>`);
    const el = $(where);
    el._detail = d;
    const showVer = i => { el.querySelector('.wg-pre').textContent = d.history[i].text || '(no text)';
      el.querySelectorAll('[data-ver]').forEach(b => b.classList.toggle('on', +b.dataset.ver === i)); openDetail.ver = i; };
    el.querySelectorAll('[data-ver]').forEach(b => b.onclick = () => showVer(+b.dataset.ver));
    if (openDetail.ver !== null && d.history && d.history[openDetail.ver]) showVer(openDetail.ver);
    if (!refresh) { openSection(el); el.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); }
  }

  function openSection(el) {           // unfold the section holding el (makeCollapsible's fold)
    const body = el.closest('.sec-body');
    if (body && body.classList.contains('hidden')) { const h = body.previousElementSibling; if (h) h.click(); }
  }

  function zoomTo(poly) {
    const xs = poly.map(p => p[0]), ys = poly.map(p => p[1]);
    const w = Math.max(...xs) - Math.min(...xs), h = Math.max(...ys) - Math.min(...ys);
    map.center((Math.max(...xs) + Math.min(...xs)) / 2, (Math.max(...ys) + Math.min(...ys)) / 2, Math.min(map.W / (w * 1.6 || 1), map.H / (h * 1.6 || 1), 40));
  }

  async function startFollow(id, action, loadPoly) {
    let d;
    try { d = await getJSON(`/api/warngen/details?kind=warning&id=${id}`); } catch (e) { alert(e.message); return; }
    const f = d.fields || {};
    if (D.poly.length && !['SVS', 'FFS'].includes(product()) && !confirm('Replace the draft you are working on with this follow-up?')) return;
    apply({ ...f, product: d.code.startsWith('FFW') ? 'FFS' : 'SVS', poly: loadPoly ? d.poly : [], tags: f.tags });
    fillFollow(); $('wgFollow').value = String(id); fillFollow();
    $('wgAction').value = action;
    D.tags = { ...(f.tags || {}) };
    renderTags(); schedule();
    if (loadPoly) useTool('wgedit');
    openSection($('wgProduct')); $('wgProduct').scrollIntoView({ block: 'start', behavior: 'smooth' });
  }

  async function onListClick(e) {
    const b = e.target.closest('button[data-wg]');
    if (!b) return;
    const id = +b.dataset.id, kind = b.dataset.kind || 'warning', a = b.dataset.wg;
    const box = e.currentTarget.id === 'wgAutoList' || e.currentTarget.id === 'wgAutoDetail' ? 'wgAutoDetail' : 'wgActiveDetail';
    if (a === 'details') details(kind, id, box);
    else if (a === 'close') { setHTML(e.currentTarget.id, ''); openDetail = null; }
    else if (a === 'copydetail') {
      const d = e.currentTarget._detail; if (!d) return;
      try { await navigator.clipboard.writeText(d.text); } catch (err) { /* no clipboard */ }
    } else if (a === 'zoom') {
      const d = await getJSON(`/api/warngen/details?kind=${kind}&id=${id}`).catch(() => null); if (d) zoomTo(d.poly);
    } else if (a === 'update') startFollow(id, 'CON', false);
    else if (a === 'extend') startFollow(id, 'EXT', false);
    else if (a === 'edit') startFollow(id, 'CON', true);
    else if (a === 'cancel') {
      if (kind === 'warning') startFollow(id, 'CAN', false);
      else if (confirm('Cancel it now?')) { await api('/api/warngen/cancel', { kind, id }).catch(err => alert(err.message)); lastLists = ''; }
    } else if (a === 'upgrade') {
      const d = await getJSON(`/api/warngen/details?kind=warning&id=${id}`).catch(() => null); if (!d) return;
      apply({ ...(d.fields || {}), product: 'TOR', poly: d.poly, tags: { detect: 'radar indicated' } });
      useTool('wgedit'); openSection($('wgProduct')); $('wgProduct').scrollIntoView({ block: 'start', behavior: 'smooth' });
    }
  }

  // ------------------------------------------------------------------ set up
  function init() {
    setHTML('wgWatchProbs', WATCH_PROBS.map(([k, l]) => `<label class="wg-field">${l}<input id="wgP_${k}" type="number" min="0" max="100" step="5" placeholder="auto"></label>`).join(''));
    for (const [id, opts] of [['wgOTor', [0, 2, 5, 10, 15, 30, 45, 60]], ['wgOWind', [0, 5, 15, 30, 45, 60]], ['wgOHail', [0, 5, 15, 30, 45, 60]]])
      setHTML(id, opts.map(v => `<option value="${v}">${v}%</option>`).join(''));
    $('wgOWind').value = 15; $('wgOHail').value = 15; $('wgOTor').value = 2;
    try { show = { ...show, ...JSON.parse(localStorage.getItem(SHOW_KEY) || '{}') }; } catch (e) { /* defaults */ }
    $('wgFill').value = show.fill; $('wgThick').value = show.thick;
    $('wgLabels').checked = show.labels; $('wgCountdown').checked = show.countdown; $('wgSeverity').checked = show.severity;
    const saveShow = () => {
      show = { fill: +$('wgFill').value, thick: +$('wgThick').value, labels: $('wgLabels').checked, countdown: $('wgCountdown').checked, severity: $('wgSeverity').checked };
      try { localStorage.setItem(SHOW_KEY, JSON.stringify(show)); } catch (e) { /* private window */ }
      map.redraw();
    };
    for (const id of ['wgFill', 'wgThick', 'wgLabels', 'wgCountdown', 'wgSeverity']) $(id).addEventListener('input', saveShow);

    $('wgProduct').onchange = () => onProduct(true);
    $('wgFollow').onchange = () => { fillFollow(); D.tags = {}; renderTags(); schedule(); };
    $('wgAction').onchange = () => { renderTags(); schedule(); };
    $('wgTags').addEventListener('click', e => {
      const b = e.target.closest('button[data-tag]'); if (!b) return;
      D.tags[b.dataset.tag] = b.dataset.v; fixTags(b.dataset.tag); renderTags(); schedule();
    });
    $('wgTags').addEventListener('change', e => {
      const c = e.target.closest('input[data-tag]'); if (!c) return;
      D.tags[c.dataset.tag] = c.checked; fixTags(c.dataset.tag); renderTags(); schedule();
    });
    $('wgDurations').addEventListener('click', e => {
      const b = e.target.closest('button[data-min]'); if (!b) return;
      if (b.dataset.min === 'custom') $('wgMinutes').focus(); else $('wgMinutes').value = b.dataset.min;
      renderDurations(); schedule();
    });
    $('tab-warngen').addEventListener('input', e => {
      if (e.target.id === 'wgText') { D.edited = true; $('wgTextState').textContent = 'Edited by hand: Generate warning writes it again from the fields'; return; }
      if (['wgFill', 'wgThick'].includes(e.target.id)) return;
      if (e.target.id === 'wgMinutes') renderDurations();
      if (e.target.id === 'wgWind' || e.target.id === 'wgHail') fixTags('');
      if (e.target.id === 'wgDir' || e.target.id === 'wgSpeed') map.redraw();
      schedule();
    });
    $('wgStormList').onchange = () => { const s = D.storms[+$('wgStormList').value]; if (s) useStorm(s); };
    $('wgStormsRefresh').onclick = loadStorms;
    $('wgPickStorm').onclick = () => { loadStorms(); setTool('wgstorm'); };
    $('wgModeVertex').onclick = () => { if (S.tool !== 'wgvertex' && D.poly.length && !confirm('Start a new polygon?')) return; if (S.tool !== 'wgvertex') setPoly([]); useTool('wgvertex'); };
    $('wgModeFree').onclick = () => setTool('wgfree');
    $('wgModeEdit').onclick = () => setTool('wgedit');
    $('wgAuto').onclick = autoPolygon;
    $('wgUndo').onclick = undo; $('wgRedo').onclick = redo;
    $('wgClear').onclick = () => setPoly([]);
    $('wgIssue').onclick = issue;
    $('wgGenerate').onclick = () => { D.edited = false; preview(); };
    $('wgPreview').onclick = () => { openSection($('wgText')); $('wgText').scrollIntoView({ block: 'start', behavior: 'smooth' }); if (D.poly.length >= 3) zoomTo(D.poly); preview(); };
    $('wgCopy').onclick = copyText;
    $('wgSave').onclick = () => { try { localStorage.setItem(KEY, JSON.stringify({ ...collect(), text: D.edited ? $('wgText').value : undefined })); note('Draft saved in this browser.'); } catch (e) { note('Could not save: ' + e.message); } };
    $('wgReset').onclick = () => resetDraft(false);
    $('wgCancel').onclick = () => {
      if ((D.poly.length || D.edited) && !confirm('Discard this draft?')) return;
      resetDraft(true); D.undo = []; D.redo = []; if (S.tool.startsWith('wg')) setTool('pan');
      try { localStorage.removeItem(KEY); } catch (e) { /* none */ } note('Draft discarded.');
    };
    for (const id of ['wgActive', 'wgAutoList', 'wgActiveDetail', 'wgAutoDetail']) $(id).addEventListener('click', onListClick);
    document.addEventListener('keydown', e => {
      if (!$('tab-warngen').classList.contains('on') && !S.tool.startsWith('wg')) return;
      const typing = /INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName || '');
      if (e.key === 'Escape' && S.tool.startsWith('wg')) { if (S.tool === 'wgvertex' && D.poly.length >= 3) useTool('wgedit'); else useTool('pan'); }
      else if (e.key === 'Enter' && S.tool === 'wgvertex' && !typing) { e.preventDefault(); finishVertices(); }
      else if (!typing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
      else if (!typing && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); }
      else if (!typing && (e.key === 'Delete' || e.key === 'Backspace') && S.tool === 'wgedit' && D.hover >= 0) { e.preventDefault(); removeVertex(D.hover); D.hover = -1; }
    });
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(KEY) || 'null'); } catch (e) { saved = null; }
    if (saved && saved.product) { apply(saved); if (saved.text) { $('wgText').value = saved.text; D.edited = true; } }
    else onProduct(true);
  }

  // the run's state, every poll: lists, countdowns, the follow-up list, a fresh preview now and then
  function onPoll() {
    $('wgNoRun').classList.toggle('hidden', !!(S.run && S.run.t !== undefined));
    if (!S.run) return;
    renderLists(false);
    renderTimes();
    const now = Date.now();
    if ($('tab-warngen').classList.contains('on') && now - refreshed > 15000) { refreshed = now; schedule(); }
    if (openDetail && now - openDetail.at > 5000) { openDetail.at = now; details(openDetail.kind, openDetail.id, openDetail.where, true); }
  }

  function onTab(name) {                // leaving the tab puts the drawing tools away; the draft stays as it is
    if (name !== 'warngen' && S.tool.startsWith('wg')) setTool('pan');
    if (name === 'warngen') { loadStorms(); schedule(); }
  }

  // the map's warning layer (app.js drawWarnings): fill and outline as the Map display settings say, then labels
  const style = () => show;
  function showWarning(w) {            // a click on a warning on the map: its details here
    const b = document.querySelector('.tabs button[data-tab="warngen"]');
    if (b && !b.classList.contains('on')) b.click();
    if (typeof showPanel === 'function') showPanel(true);
    details('warning', w.id, w.manual ? 'wgActiveDetail' : 'wgAutoDetail');
  }

  return { init, onPoll, onTab, draw, drawLabels, drawProducts, click, dblClick, press, grabbable, freehand, hover, warningAt,
    showWarning, style, TOOL_HINTS, COLOR_KEY };
})();
window.Warngen = Warngen;
