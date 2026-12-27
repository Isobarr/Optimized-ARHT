// The loop maker (arhtmodelviewer/loops.py): an MP4 (up to 4K at 60 fps) or a GIF of one radar over a range of its volumes,
// with one to four products side by side or one after another, on the map area in view or following a storm at that zoom.
const LoopMaker = (() => {
  const $ = id => document.getElementById(id);
  const MAX = 4, SCANS = 30;                          // products; the scans a loop starts out with (the newest)
  const PRODUCTS = [['BR', 'Reflectivity', ['BR', 'REF']], ['BV', 'Velocity', ['BV', 'VEL', 'SRV']], ['CC', 'Correlation coefficient', ['CC', 'RHO']],
    ['ZDR', 'Differential reflectivity', ['ZDR']], ['SW', 'Spectrum width', ['SW']], ['PHI', 'Differential phase', ['PHI']]];
  const FORMATS = {
    mp4: { sizes: [['3840x2160', '4K (3840 × 2160)'], ['2560x1440', '1440p (2560 × 1440)'], ['1920x1080', '1080p (1920 × 1080)'], ['1280x720', '720p (1280 × 720)'],
      ['2160x2160', 'Square (2160 × 2160)'], ['2160x3840', 'Phone, upright (2160 × 3840)']], size: '3840x2160', fps: [60, 30] },
    gif: { sizes: [['1920x1080', '1080p (1920 × 1080)'], ['1280x720', '720p (1280 × 720)'], ['960x540', '540p (960 × 540)'], ['1080x1080', 'Square (1080 × 1080)']],
      size: '1280x720', fps: [25, 50] },
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const options = (list, now) => list.map(([v, t]) => `<option value="${esc(v)}"${v === now ? ' selected' : ''}>${esc(t)}</option>`).join('');
  let src = [], run = null, timer = null, job = null, pals = [];
  let rows = [{ product: 'BR', palette: '' }, { product: 'BV', palette: '' }];
  try {
    const kept = JSON.parse(localStorage.getItem('oarht.loopProducts'));
    if (Array.isArray(kept) && kept.length && kept.every(r => PRODUCTS.some(p => p[0] === r.product))) rows = kept.slice(0, MAX);
  } catch (e) { /* private window */ }

  function build() {
    if ($('lmOverlay')) return;
    const d = document.createElement('div');
    d.id = 'lmOverlay'; d.className = 'modal hidden'; d.setAttribute('role', 'dialog');
    d.innerHTML = `<div class="modal-box lm-box">
      <div class="modal-head"><b>Loop maker</b><span id="lmRun" class="meta"></span><span class="grow"></span>
        <button id="lmClose" class="icon" title="Close (Esc)" aria-label="Close">✕</button></div>
      <div class="lm-body">
        <div class="lm-form">
          <label>Radar <select id="lmSite"></select></label>
          <div class="lm-field">Products<div id="lmRows"></div>
            <button id="lmAdd" title="Up to ${MAX} products in one loop">+ Add a product</button></div>
          <label id="lmTurnsRow" title="Side by side: all in one picture, in step. One after another: the whole loop of the first, then the next">Show them
            <select id="lmTurns"><option value="">Side by side</option><option value="1">One after another</option></select></label>
          <label title="My map view: exactly where the map is now. Follow: the same zoom, with the storm or tornado kept in the middle">Camera
            <select id="lmFollow"></select></label>
          <label>Tilt <select id="lmTilt"></select></label>
          <div class="lm-pair"><label>From <select id="lmFirst"></select></label><label>To <select id="lmLast"></select></label></div>
          <label>Format <select id="lmFmt"><option value="mp4">MP4 video</option><option value="gif">GIF</option></select></label>
          <label>Size <select id="lmSize"></select></label>
          <div class="lm-pair"><label title="Smooth: the echo glides from scan to scan with the storm (the frames between scans are made up). Scan by scan: only the real scans">Motion
            <select id="lmSmooth"><option value="1">Smooth</option><option value="">Scan by scan</option></select></label>
          <label id="lmFpsRow">Frame rate <select id="lmFps"></select></label></div>
          <label>Time per scan <select id="lmMs"><option value="120">0.12 s</option><option value="250" selected>0.25 s</option>
            <option value="500">0.5 s</option><option value="1000">1 s</option></select></label>
          <label class="chk"><input id="lmTracks" type="checkbox" checked> Tornado tracks</label>
          <p id="lmInfo" class="hint"></p>
          <div class="lm-foot"><div class="row"><button id="lmMake" class="primary">Make the loop</button><button id="lmCancel" class="hidden">Cancel</button></div>
            <p id="lmMsg" class="hint" role="status"></p></div>
        </div>
        <div class="lm-view"><img id="lmImg" class="hidden" alt="The finished loop"><video id="lmVid" class="hidden" loop muted autoplay playsinline controls></video>
          <a id="lmDl" class="hidden" href="#">Download</a></div>
      </div></div>`;
    document.body.appendChild(d);
    $('lmClose').onclick = close;
    d.addEventListener('mousedown', e => { if (e.target === d) close(); });
    document.addEventListener('keydown', e => { if (e.code === 'Escape' && !d.classList.contains('hidden')) close(); });
    $('lmSite').onchange = fillSite;
    $('lmAdd').onclick = () => {
      const free = PRODUCTS.find(p => !rows.some(r => r.product === p[0])) || PRODUCTS[0];
      rows.push({ product: free[0], palette: '' }); showRows();
    };
    $('lmFmt').onchange = fillFormat;
    for (const id of ['lmTurns', 'lmFollow', 'lmFirst', 'lmLast', 'lmSize', 'lmSmooth', 'lmFps', 'lmMs']) $(id).addEventListener('change', showInfo);
    $('lmMake').onclick = make;
    $('lmCancel').onclick = () => job && fetch('/api/loop/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ job }) });
    fillFormat();
  }

  async function open(runId) {
    build();
    $('lmOverlay').classList.remove('hidden');
    if (!job) $('lmMsg').textContent = 'Reading the run’s radars…';
    let tors;
    try {
      const r = await fetch('/api/loop/sources' + (runId ? '?run=' + encodeURIComponent(runId) : ''));
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || r.statusText);
      src = d.sources; run = d.run; tors = d.tornadoes;
      pals = await (await fetch('/api/palettes')).json();
    } catch (e) { $('lmMsg').textContent = 'No radar data: ' + e.message; return; }
    $('lmRun').textContent = 'run ' + run;
    $('lmSite').innerHTML = src.map(s => `<option value="${esc(s.site)}">${esc(s.site)} (${s.volumes.length} volumes)</option>`).join('');
    if (S.radar && src.some(s => s.site === S.radar)) $('lmSite').value = S.radar;
    $('lmFollow').innerHTML = options([['', 'My map view (stays put)'], ['storm', 'Follow the storm in the middle of my map'],
      ...tors.map(t => [String(t.id), `Follow tornado ${t.id} (EF${t.ef}, ${t.from}–${t.to})`])]);
    fillSite(); showRows();
    $('lmMake').disabled = !!job || !src.length;
    if (!job) $('lmMsg').textContent = src.length ? '' : 'This run has no Level II files yet.';
  }

  function fillSite() {
    const s = src.find(q => q.site === $('lmSite').value);
    if (!s) return;
    $('lmTilt').innerHTML = s.tilts.map(t => `<option value="${t}">${t.toFixed(1)}°</option>`).join('');
    const opts = s.volumes.map(v => `<option value="${v.name}">${v.time.slice(11)}</option>`).join('');
    $('lmFirst').innerHTML = opts; $('lmLast').innerHTML = opts;
    $('lmFirst').selectedIndex = Math.max(0, s.volumes.length - SCANS); $('lmLast').selectedIndex = s.volumes.length - 1;
    showInfo();
  }

  function fillFormat() {
    const f = FORMATS[$('lmFmt').value];
    $('lmSize').innerHTML = options(f.sizes, f.size);
    $('lmFps').innerHTML = f.fps.map(n => `<option value="${n}">${n} fps</option>`).join('');
    showInfo();
  }

  function showRows() {
    try { localStorage.setItem('oarht.loopProducts', JSON.stringify(rows)); } catch (e) { /* private window */ }
    const box = $('lmRows');
    box.innerHTML = rows.map((r, i) => {
      const want = PRODUCTS.find(p => p[0] === r.product)[2];
      const mine = pals.filter(q => want.includes(String(q.product).toUpperCase()));
      if (!mine.some(q => q.path === r.palette)) r.palette = '';
      return `<div class="lm-prod"><select data-i="${i}" data-k="product" aria-label="Product ${i + 1}">${options(PRODUCTS, r.product)}</select>
        <select data-i="${i}" data-k="palette" aria-label="Color table of product ${i + 1}" title="Color table: any .pal in the viewer's library (the Files tab adds folders)">${
        options([['', 'Built-in colors'], ...mine.map(q => [q.path, q.name])], r.palette)}</select>
        <button data-i="${i}" class="icon" title="Take this product out" aria-label="Take product ${i + 1} out"${rows.length > 1 ? '' : ' disabled'}>✕</button></div>`;
    }).join('');
    box.querySelectorAll('select').forEach(el => { el.onchange = () => { rows[+el.dataset.i][el.dataset.k] = el.value; showRows(); }; });
    box.querySelectorAll('button').forEach(el => { el.onclick = () => { rows.splice(+el.dataset.i, 1); showRows(); }; });
    $('lmAdd').disabled = rows.length >= MAX;
    $('lmTurnsRow').classList.toggle('hidden', rows.length < 2);
    showInfo();
  }

  // how long the loop will be, and what it covers
  function showInfo() {
    const n = Math.abs($('lmLast').selectedIndex - $('lmFirst').selectedIndex) + 1, smooth = !!$('lmSmooth').value, gif = $('lmFmt').value === 'gif';
    $('lmFpsRow').classList.toggle('hidden', !smooth);
    const once = (smooth ? n - 1 : n) * +$('lmMs').value / 1000 + 1, s = once * ($('lmTurns').value && rows.length > 1 ? rows.length : 1);
    const km = Math.round(map.W / map.scale);
    $('lmInfo').textContent = `${n} scan${n === 1 ? '' : 's'}, about ${s.toFixed(1)} s. ${$('lmFollow').value ? 'Follows it at your map’s zoom' : 'Shows your map view'}: ${km} km (${
      Math.round(km * 0.6214)} mi) across. Zoom the map first to change that.${gif && smooth ? ' Smooth GIFs get big (tens of MB): use MP4 where you can.' : ''}`;
  }

  async function make() {
    const smooth = !!$('lmSmooth').value, follow = $('lmFollow').value, fr = S.frames && S.frames[S.frameIdx];
    const body = { run, site: $('lmSite').value, products: rows, turns: !!$('lmTurns').value && rows.length > 1, tilt: +$('lmTilt').value,
      first: $('lmFirst').value, last: $('lmLast').value, format: $('lmFmt').value, size: $('lmSize').value.split('x').map(Number),
      smooth, fps: smooth || $('lmFmt').value === 'gif' ? +$('lmFps').value : 30, scan_ms: +$('lmMs').value, tracks: $('lmTracks').checked,
      follow: follow === '' ? null : follow === 'storm' ? follow : +follow, at: fr && !S.detached ? fr.t : null,
      box: { cx: map.cx, cy: map.cy, w: map.W / map.scale } };
    $('lmMake').disabled = true; $('lmDl').classList.add('hidden');
    $('lmMsg').textContent = 'Starting…';
    try {
      const r = await fetch('/api/loop/make', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || r.statusText);
      job = d.job;
    } catch (e) { $('lmMsg').textContent = 'Could not start: ' + e.message; $('lmMake').disabled = false; return; }
    $('lmCancel').classList.remove('hidden');
    clearInterval(timer);
    timer = setInterval(watch, 700);
  }

  async function watch() {
    let s;
    try { s = await (await fetch('/api/loop/status?job=' + job)).json(); } catch (e) { return; }      // asked again in a moment
    if (!job) return;
    if (s.state === 'running') { $('lmMsg').textContent = s.total ? `${s.doing} ${s.done} of ${s.total}` : 'Starting…'; return; }
    clearInterval(timer); job = null;
    $('lmMake').disabled = false; $('lmCancel').classList.add('hidden');
    if (s.state !== 'done') { $('lmMsg').textContent = s.state === 'cancelled' ? 'Cancelled' : 'The loop failed: ' + (s.error || s.state); return; }
    const url = '/api/loop/file?name=' + encodeURIComponent(s.name), video = s.name.endsWith('.mp4');
    $('lmImg').classList.toggle('hidden', video); $('lmVid').classList.toggle('hidden', !video);
    $(video ? 'lmImg' : 'lmVid').removeAttribute('src');
    $(video ? 'lmVid' : 'lmImg').src = url + '&t=' + Date.now();
    $('lmDl').href = url + '&download=1'; $('lmDl').classList.remove('hidden');
    $('lmDl').textContent = `Download the ${video ? 'MP4' : 'GIF'}`;
    $('lmMsg').textContent = `Done: output\\loops\\${s.name}`;
  }

  function close() { const d = $('lmOverlay'); if (d) { d.classList.add('hidden'); $('lmVid').pause(); } }
  return { open, close };
})();
