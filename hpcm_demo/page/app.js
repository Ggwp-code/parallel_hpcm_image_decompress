'use strict';
// Decoder ladder page (recording format version 2). Every time shown comes from a saved recording or a running
// job's partial results; the page never invents a number. Replays run on one shared clock at real speed.

const RUNGS = [['stock', 'Stock HPCM'], ['native', '+ native rANS decoder'], ['overlap', '+ CPU/GPU overlap'],
  ['tiles512-1', '+ split into 512 px tiles, 1 worker'], ['tiles512-4', '+ 4 workers on those tiles'],
  ['tiles256-4', '256 px tiles, 4 workers'], ['fp16', 'FP16 synthesis (changes pixels)']];
const LABEL = Object.fromEntries(RUNGS);
const IDS = RUNGS.map(r => r[0]);
const DEFAULT_TICKS = ['stock', 'native', 'overlap', 'tiles512-1', 'tiles512-4'];
const AGAINST = {stock: 'Stock HPCM', 'tiles512-1': 'the 1-worker decode of the same 512 px file',
  'tiles256-1': 'the serial decode of the same 256 px file'};
const PHASES = [['hyper', 'hyperprior (GPU)'], ['prior', 'prior networks (GPU)'], ['rans', 'entropy decoding (CPU)'],
  ['synthesis', 'synthesis (GPU)']];
const DS = {clic: 'CLIC', tecnick: 'Tecnick'};
const WORKERS = [1, 2, 3, 4];
const NA = 'not available';
const LIVE = 'Measured just now, one decoder at a time on this GPU, replayed side by side.';
const ANATOMY = 'instrumented pass, not the timed one';
const CAMPAIGN = '2026-11-27 campaign';  // hpcm_demo/reference.py reads only the tiled-*-20261127-* and 20261127 aggregate reports
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)');
const ICON = {
  play: '<path d="M5 3.5v9l7.5-4.5z" fill="currentColor"/>',
  check: '<path d="M3 8.5l3.2 3.2L13 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  cross: '<path d="M4.5 4.5l7 7m0-7l-7 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  spinner: '<circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-dasharray="24 11"/>',
  none: '',
};

let mode = 'replay', session = {races: []}, evidence = {}, ds = 'clic', list = [];
let pick = null;      // {dataset, stem, hw} of the chosen photo
let shown = null;     // the race on screen: a saved recording, or the running race job's partial results
let sel = null;       // rung id shown in the photo panel
let ticks = new Set(DEFAULT_TICKS);
let job = null;       // the job this page is following
let fresh = -1;       // index in session.races of the race measured by this page load: only it is "just now"
let kshown = null, kFresh = false, kSel = 4, seamK = -1;
let running = null, krunning = null;  // rung id / worker count being measured right now
let anim = null, clock = Infinity, kclock = Infinity;  // one rAF handle; Infinity = final state
let scale = 1, kscale = 1;
let rate = 1;  // replay speed: 1 = real time; the clock still shows measured time
const rows = {}, krows = {};

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const num = x => typeof x === 'number' && Number.isFinite(x);
const ms = v => num(v) ? (Math.abs(v) >= 100 ? Math.round(v) : v.toFixed(1)) + ' ms' : NA;
const secs = v => num(v) ? (v / 1000).toFixed(2) + ' s' : NA;
const db = (v, d) => num(v) ? v.toFixed(d) + ' dB' : NA;
const pct = (v, T) => (100 * v / T).toFixed(3) + '%';
const times = v => num(v) ? v.toFixed(2) + 'x' : NA;
const signed = (v, d = 1) => (v < 0 ? '-' : '+') + Math.abs(v).toFixed(d);
const bytes = v => num(v) ? v.toLocaleString('en-US') + ' bytes' : NA;
const url = p => mode === 'export' ? p : '/files/' + String(p).split('/').map(encodeURIComponent).join('/');
const icon = (n, label) => `<svg class="i i-${n}" viewBox="0 0 16 16" width="16" height="16"` +
  `${label ? ` role="img" aria-label="${esc(label)}"` : ' aria-hidden="true"'}>${ICON[n]}</svg>`;
const wait = t => new Promise(r => setTimeout(r, t));
const results = race => Object.fromEntries(((race && race.rungs) || []).map(r => [r.id, r]));
const timed = race => ((race && race.rungs) || []).filter(r => !r.error && num(r.ms));
const fastest = list => list.length ? list.reduce((a, b) => b.ms < a.ms ? b : a) : null;
const ticksLocked = () => mode !== 'live' || (!!job && job.kind !== 'prepare');  // ticking is fine while a photo is prepared
const setHTML = (el, html) => { if (el._html !== html) { el._html = html; el.innerHTML = html; } };  // polls must not rebuild unchanged DOM
const lastIndex = (arr, f) => { for (let i = arr.length - 1; i >= 0; i--) if (f(arr[i])) return i; return -1; };

async function getJSON(path) {
  const r = await fetch(path, {cache: 'no-store'});
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `${path}: HTTP ${r.status}`);
  return body;
}

function note(kind, text, err = false, spin = false) {
  const el = $(kind === 'kodak' ? '#kstate' : '#state');
  const html = text ? (spin ? icon('spinner') : err ? icon('cross') : '') + `<span>${esc(text)}</span>` : '';
  if (el.dataset.html === html) return;  // a status line re-announces only when it changes
  el.dataset.html = html;
  el.innerHTML = html;
  el.classList.toggle('err', err);
}

// ---------- shared clock ----------

function stop() {
  const a = anim;
  if (!a) return;
  anim = null;
  cancelAnimationFrame(a.raf);
  a.tick(a.T);
  a.done();
}

function play(T, tick, done) {
  stop();
  if (REDUCED.matches) { tick(T); done(); return; }
  const a = anim = {T, tick, done, t0: performance.now(), rate};
  const frame = () => {
    if (anim !== a) return;
    const t = Math.min((performance.now() - a.t0) * a.rate, T);
    tick(t);
    if (t < T) a.raf = requestAnimationFrame(frame);
    else { anim = null; done(); }
  };
  tick(0);
  a.raf = requestAnimationFrame(frame);
}

// ---------- the ladder ----------

const TRACK = '<i class="bar"></i><i class="ref" tabindex="0" role="img" hidden></i><span class="err" hidden></span>';

function setRef(el, tip, left) {  // a hidden tick draws nothing: no campaign data, no tick
  el.hidden = !tip;
  if (!tip) return;
  el.style.left = left;
  el.dataset.tip = tip;
  el.setAttribute('aria-label', tip);
}

function buildLadder() {
  $('#rungs').innerHTML = RUNGS.map(([id, label]) => `<li class="rung" data-id="${id}">
      <input type="checkbox" aria-label="Race ${esc(label)}"><button type="button" class="name" title="Show this decode in the photo panel">${esc(label)}</button>
      <span class="ms"></span><span class="mark"></span><div class="track">${TRACK}</div></li>`).join('');
  for (const li of $$('#rungs .rung')) {
    const id = li.dataset.id, el = rows[id] = {li, cb: $('input', li), name: $('.name', li), ms: $('.ms', li),
      mark: $('.mark', li), bar: $('.bar', li), ref: $('.ref', li), err: $('.err', li)};
    el.cb.onchange = () => { el.cb.checked ? ticks.add(id) : ticks.delete(id); layoutLadder(); paintLadder(clock); controls(); };
    el.name.onclick = () => select(id);
  }
}

function refTip(r) {
  const ref = r && !r.error && r.reference;
  if (!ref || !num(ref.median_ms)) return '';  // the campaign did not time this rung or photo
  const n = ref.processes, set = DS[shown.photo.dataset] || shown.photo.dataset;
  return `${CAMPAIGN}: median of ${num(n) ? n : NA} ${n === 1 ? 'run' : 'runs'} on ${set}: ${ms(ref.median_ms)}` +
    (num(ref.min_ms) && num(ref.max_ms) ? ` (range ${ms(ref.min_ms)} to ${ms(ref.max_ms)})` : '') +
    (num(n) && n < 3 ? '; fewer than 3 processes, not a reported result' : '');
}

function markIcon(r) {
  if (!r) return '';
  if (r.error) return icon('cross', 'failed');
  if (r.id === 'fp16') return icon('cross', 'not bit-exact');
  const ex = r.exact || {}, who = AGAINST[ex.against] || ex.against;
  if (!ex.against) return '';  // stock and tiles512-1 are the references
  return ex.equal === true ? icon('check', 'bit-exact against ' + who) : ex.equal === false ? icon('cross', 'not bit-exact against ' + who) : '';
}

function layoutLadder() {
  const res = results(shown), lead = fastest(timed(shown));
  scale = Math.max(1, ...Object.values(res).flatMap(r => [r.ms, r.reference && r.reference.max_ms]).filter(num)) * 1.04;
  for (const [id, el] of Object.entries(rows)) {
    const r = res[id];
    el.cb.checked = ticks.has(id);
    el.cb.disabled = ticksLocked();
    el.li.classList.toggle('off', !ticks.has(id) && !r);
    el.li.classList.toggle('fail', !!(r && r.error));
    el.li.classList.toggle('sel', id === sel);
    el.name.setAttribute('aria-pressed', String(id === sel));
    setHTML(el.mark, id === running ? icon('spinner', 'measuring now') : markIcon(r));
    const tip = refTip(r), failed = !!(r && r.error);
    setRef(el.ref, tip, tip ? pct(r.reference.median_ms, scale) : '');
    el.bar.hidden = failed;
    el.err.hidden = !failed;
    el.err.textContent = failed ? r.error : '';
    el.err.title = failed ? r.error : '';  // the row shows one line; the frame and the reasons show it in full
    el.ms.classList.toggle('wait', id === running);
    el.lead = !!lead && lead.id === id;
  }
}

function paintLadder(t) {
  const res = results(shown);
  for (const [id, el] of Object.entries(rows)) {
    const r = res[id], ok = r && !r.error && num(r.ms);
    el.ms.textContent = ok ? ms(Math.min(t, r.ms)) : id === running ? 'measuring' : r && r.error ? 'failed' : '';
    el.bar.style.width = ok ? pct(Math.min(t, r.ms), scale) : '0';
    el.li.classList.toggle('lead', !!ok && el.lead && t >= r.ms);
  }
}

// ---------- the photo panel ----------

function verdict(r) {
  if (!r || r.error) return '';
  if (r.id === 'fp16') {
    const o = results(shown).overlap;
    const other = o && num(o.psnr_db) && num(r.psnr_db)
      ? `${db(o.psnr_db, 4)} for + CPU/GPU overlap, a change of ${signed(r.psnr_db - o.psnr_db, 5)} dB` : `+ CPU/GPU overlap: ${NA}`;
    return `${icon('cross')}<span>Not bit-exact. PSNR against the source photo: ${db(r.psnr_db, 4)}, against ${other}.</span>`;
  }
  if (r.id === 'stock') return '<span>Reference decode: the native rANS and overlap rungs must reproduce its pixels exactly.</span>';
  if (r.id === 'tiles512-1') return '<span>Reference decode of the 512 px tiled file: the 4-worker rung must reproduce its pixels exactly.</span>';
  const ex = r.exact || {}, who = AGAINST[ex.against] || ex.against;
  if (!who) return `<span>Exactness: ${NA}.</span>`;
  if (ex.equal === true) return `${icon('check')}<span>Bit-exact against ${esc(who)}: torch.equal on the decoded image.</span>`;
  if (ex.equal === false) return `${icon('cross')}<span>Not bit-exact against ${esc(who)}.</span>`;
  return `<span>Exactness against ${esc(who)}: ${NA}${ex.reference_error ? ` (that decode failed: ${esc(ex.reference_error)})` : ''}.</span>`;
}

function cost(r) {
  if (!r || r.error || (r.file !== 't512' && r.file !== 't256')) return '';
  const size = r.file === 't512' ? 512 : 256, set = shown.photo.dataset, f = shown.photo.files || {};
  const w = f.whole || {}, t = f[r.file] || {};
  const whole = ['overlap', 'stock', 'native'].map(id => results(shown)[id]).find(x => x && num(x.psnr_db));
  const more = num(w.bytes) && num(t.bytes) && w.bytes > 0 ? ` (${signed(100 * (t.bytes - w.bytes) / w.bytes)}%)` : '';
  const agg = evidence && evidence.tiles && evidence.tiles.datasets && evidence.tiles.datasets[set];
  const ts = agg && agg.tile_sizes && agg.tile_sizes[size];
  const bd = ts && num(ts.bd_rate_percent)
    ? `Over all ${num(agg.images) ? agg.images + ' ' : ''}${DS[set] || set} photos, ${size} px tiles cost ${signed(ts.bd_rate_percent)}% BD-rate (more bits at equal quality).`
    : `BD-rate of ${size} px tiles: ${NA}${ts && ts.bd_rate_undefined ? ' (' + esc(ts.bd_rate_undefined) + ')' : ''}.`;
  const zoom = r.file === 't512' && shown.seams && shown.seams.length
    ? `<button type="button" class="quiet small" id="zoom" aria-pressed="${seamK >= 0}">${seamK >= 0 ? 'Back to the photo' : 'Zoom on a tile boundary'}</button>` : '';
  return `Tiling makes a different file: ${num(t.tiles) ? t.tiles + ' tiles, ' : ''}${bytes(t.bytes)} against ${bytes(w.bytes)} whole${more}; ` +
    `PSNR ${db(r.psnr_db, 2)} against ${whole ? db(whole.psnr_db, 2) : NA}. ${bd}${zoom}`;
}

// The zoom replaces the photo in the frame: at 1280x720 there is no room for both.
function seamView(r) {
  const s = shown.seams[seamK], [H, W] = shown.photo.hw, size = num(s.size) ? s.size : 96;
  const left = Math.min(Math.max(s.x - size / 2, 0), Math.max(W - size, 0)), at = pct(s.x - left, size);
  const mk = `<i class="mk up" style="left:${at}"></i><i class="mk dn" style="left:${at}"></i>`;
  const crop = (cap, img) => `<figure><figcaption>${cap}</figcaption><div class="crop"><img alt="${cap}: crop across the tile boundary" src="${esc(url(img))}">${mk}</div></figure>`;
  const others = shown.seams.length > 1 ? shown.seams.map((x, i) =>
    `<button type="button" class="quiet small" data-k="${i}" aria-pressed="${i === seamK}">x = ${esc(x.x)}</button>`).join('') : '';
  return `<div class="seamview">${crop('Whole file', s.whole)}${crop('512 px tiles', s.tiled)}<div class="about"><span class="muted">${num(s.size) ? s.size : NA} px crops across the tile boundary (marked), ` +
    `enlarged without smoothing.</span>${others}</div></div>`;
}

function steps(j) {
  const want = j.body && j.body.rungs, rungLabels = new Set(Object.values(LABEL));
  const list = j.steps.filter(s => !rungLabels.has(s.label));  // rung steps are shown on the ladder itself
  const head = j.kind === 'prepare' ? `Preparing ${pick.stem}` : `Racing ${want ? want.length : ''} rungs on ${pick.stem}`;
  const items = list.map(s => `<li class="${esc(s.state)}">${icon(s.state === 'done' ? 'check' : s.state === 'running' ? 'spinner' : 'none')}` +
    `<span>${esc(s.label)}</span><span class="t">${s.state === 'done' && num(s.ms) && s.ms > 0 ? ms(s.ms) : ''}</span></li>`).join('');
  const tail = j.kind === 'race' ? '<li class="pending">' + icon('none') + '<span>Each rung runs alone on the GPU after one untimed warm-up. The photos appear when the race is saved.</span></li>' : '';
  return `<div class="steps"><h3>${esc(head)}</h3><ol>${items || (j.kind === 'prepare' ? `<li class="running">${icon('spinner')}<span>Starting</span></li>` : '')}${tail}</ol></div>`;
}

function layoutPhoto() {
  const p = (shown && shown.photo) || pick, r = shown && results(shown)[sel];
  const hw = p && p.hw;
  setHTML($('#cap'), p ? `<span><b>${esc(p.stem)}</b>, ${esc(DS[p.dataset] || p.dataset)}${hw ? `, ${hw[1]} x ${hw[0]} px` : ''}</span>` +
    (r && !(job && job.body) ? `<span>Showing: ${esc(LABEL[r.id] || r.id)}</span>` : '') : '');
  let frame = '', said = '', costLine = '';
  if (job && job.body && job.kind !== 'kodak') frame = steps(job);
  else if (!p) frame = `<p class="empty">${mode === 'live' ? 'Pick a photo above. It is encoded once, whole and as 512 px and 256 px tiles; then race the ticked rungs on it.' : 'This session has no race.'}</p>`;
  else if (r && r.error) frame = `<p class="empty err">${esc(LABEL[r.id] || r.id)} failed: ${esc(r.error)}</p>`;
  else if (shown && shown.partial) {  // a race that stopped early saved no images
    frame = '<p class="empty">The decoded photos of this race were not saved because it stopped early. The times on the ladder were measured.</p>';
    said = verdict(r);
  } else if (!r) frame = `<p class="empty">${mode === 'live' ? "Tick rungs and press Race. Each rung's decoded photo appears here when its decode ends." : 'This rung was not in the recorded race.'}</p>`;
  else if (!r.img || !hw) frame = `<p class="empty">Decoded photo ${NA}.</p>`;
  else {
    if (seamK >= 0 && r.file === 't512' && shown.seams && shown.seams[seamK]) frame = seamView(r);
    else {
      const [H, W] = hw;
      const covers = (r.tiles || []).map(t => `<div class="cover" style="left:${pct(t.left, W)};top:${pct(t.top, H)};width:${pct(t.w, W)};height:${pct(t.h, H)}"></div>`).join('');
      frame = `<div class="pic" style="--ar:${W / H}"><img alt="${esc(LABEL[r.id])}: decoded photo" src="${esc(url(r.img))}">${covers}</div>`;
    }
    said = verdict(r);
    costLine = cost(r);
  }
  setHTML($('#frame'), frame);
  setHTML($('#verdict'), said);
  setHTML($('#cost'), costLine);
}

function paintPhoto(t) {
  const r = shown && results(shown)[sel], img = $('#frame .pic img');
  if (!r || !img || !num(r.ms)) return;
  if (!r.tiles || !r.tiles.length) { img.classList.toggle('on', t >= r.ms); return; }
  img.classList.add('on');  // tiles: covers hide every tile until its own decode ends
  $$('#frame .cover').forEach((c, i) => {
    const tile = r.tiles[i], on = tile.end_ms <= t, busy = !on && tile.start_ms <= t;
    c.classList.toggle('on', on);
    c.classList.toggle('busy', busy);
    c.textContent = busy && num(tile.worker) ? `worker ${tile.worker + 1}` : '';
  });
}

function sentence() {
  if (mode === 'live' && fresh >= 0 && session.races[fresh] === shown) return LIVE;
  const m = session.meta || {};  // load_session keeps only the latest run's meta
  return `Measured one decoder at a time${m.gpu ? ' on ' + m.gpu : ''}, replayed side by side` +
    (m.created ? `; latest recording ${String(m.created).replace('T', ' ')}.` : '.');
}

// Exactness is scoped to the file: the whole-file rungs match Stock HPCM's pixels; a tiled rung matches only the
// serial decode of its own tiled file, which is a different file with a byte and PSNR cost.
function finale(on) {
  const list = timed(shown), show = on && list.length && !job && !shown.partial && list.some(r => r.img);
  if (!show) { $('#winner').innerHTML = ''; $('#said').textContent = ''; return; }
  const exactOf = r => (r.exact || {}).equal === true;
  const st = list.find(r => r.id === 'stock'), all = fastest(list);
  const same = fastest(list.filter(r => r.file === 'whole' && (r.id === 'stock' || exactOf(r))));
  const tiled = fastest(list.filter(r => r.file !== 'whole' && (r.id === 'tiles512-1' || exactOf(r))));
  const lines = [];
  if (same) lines.push(`Same file, bit-exact with Stock HPCM: <b>${esc(LABEL[same.id])}</b>, ${ms(same.ms)}${st && st !== same ? ` (Stock HPCM ${ms(st.ms)})` : ''}.`);
  if (tiled) {
    const f = shown.photo.files || {}, w = (f.whole || {}).bytes, b = (f[tiled.file] || {}).bytes, wp = same && same.psnr_db;
    const costs = [num(w) && num(b) && w > 0 && `${signed(100 * (b - w) / w)}% bytes`,
      num(wp) && num(tiled.psnr_db) && `${signed(tiled.psnr_db - wp, 2)} dB PSNR`].filter(Boolean);
    lines.push(`Tiled file: <b>${esc(LABEL[tiled.id])}</b>, ${ms(tiled.ms)}, ${tiled.id === 'tiles512-1' ? 'the serial decode of that file'
      : 'bit-exact with the serial decode of that file'}${costs.length ? `; the file costs ${costs.join(' and ')}` : ''}.`);
  }
  if (all !== same && all !== tiled) lines.push(`Fastest overall: <b>${esc(LABEL[all.id])}</b>, ${ms(all.ms)}.`);
  $('#winner').innerHTML = lines.join('<br>');
  $('#said').textContent = sentence();
}

function paint(t) {
  clock = t;
  paintLadder(t);
  paintPhoto(t);
}

function show(race, replay = false) {
  stop();
  shown = race;
  seamK = -1;
  if (race) ticks = new Set(race.rungs.map(r => r.id));
  const best = fastest(timed(race).filter(r => (r.exact || {}).equal === true)) || fastest(timed(race));  // the panel opens on the fastest bit-exact rung
  sel = best ? best.id : race && race.rungs[0] ? race.rungs[0].id : null;
  layoutLadder();
  layoutPhoto();
  paint(Infinity);
  finale(true);
  drawWhy();
  controls();
  if (replay) replayRace();
}

function select(id) {
  sel = id;
  if (!shown || (results(shown)[id] || {}).file !== 't512') seamK = -1;
  layoutLadder();
  layoutPhoto();
  paint(clock);
}

const slowNote = () => rate < 1 ? `Replayed ${Math.round(1 / rate)}x slower than real time (measured times unchanged)` : '';

function replayRace() {
  const T = Math.max(0, ...timed(shown).map(r => r.ms));
  if (!T || job || shown.partial) return;
  if (seamK >= 0) { seamK = -1; layoutPhoto(); }
  finale(false);
  note('race', slowNote());
  play(T, paint, () => {
    clock = Infinity;
    note('race', '');
    finale(true);
    if (fresh >= 0 && session.races[fresh] === shown) fresh = -1;  // "just now" holds for the first replay only
  });
}

// ---------- section 2: why each rung is faster, or not ----------

function timeline(title, caption, rowsOf, lanes, T) {
  const step = [10, 20, 50, 100, 200, 500, 1000, 2000].find(s => T / s <= 7) || 5000;
  const axis = [];
  for (let v = 0; v <= T * 0.96; v += step) axis.push(`<span style="left:${pct(v, T)}">${v} ms</span>`);
  const names = Object.fromEntries(PHASES);
  const body = lanes.map((name, k) => `<span>${esc(name)}</span><div class="lane">${rowsOf.filter(x => x[2] === k).map(([ph, , , a, b]) =>
    `<i class="ph ph-${esc(ph)}" style="left:${pct(a, T)};width:${pct(Math.max(b - a, 0), T)}" title="${esc(names[ph] || ph)}: ${ms(b - a)}"></i>`).join('')}</div>`).join('');
  return `<figure class="tl"><figcaption><b>${esc(title)}.</b> ${caption}</figcaption>
    <div class="lanes">${body}<span></span><div class="axis">${axis.join('')}</div></div></figure>`;
}

function reasons(race) {
  const R = results(race), t = id => R[id] && !R[id].error && num(R[id].ms) ? R[id].ms : null;
  const files = race.photo.files || {}, wholeBytes = (files.whole || {}).bytes;
  const faster = (d, base, what) => d >= 0 ? `${ms(d)} (${(100 * d / base).toFixed(1)}%) faster than ${what}` : `${ms(-d)} (${(-100 * d / base).toFixed(1)}%) slower than ${what}`;
  const out = [];
  for (const id of IDS) {
    const r = R[id], v = t(id);
    if (!r) continue;
    let text;
    if (r.error) text = `<span class="err">Failed on this run: ${esc(r.error)}</span>`;
    else if (v === null) text = `Time ${NA}.`;
    else if (id === 'stock') text = `${ms(v)} on this photo with the unchanged upstream decoder. The next two rungs must reproduce its pixels exactly.`;
    else if (id === 'native') text = t('stock') ? `${faster(t('stock') - v, t('stock'), 'Stock HPCM')}. Only the entropy decoder changed, so this is the native rANS gain.`
      : `${ms(v)}. Stock HPCM was not raced, so the gain is ${NA}.`;
    else if (id === 'overlap') text = t('native') ? (t('native') > v ? `Overlap hides ${ms(t('native') - v)} of CPU decoding behind the attention step on this photo.`
      : `${ms(v - t('native'))} slower than the native rANS rung on this run, so no CPU time was hidden.`)
      : t('stock') ? `${faster(t('stock') - v, t('stock'), 'Stock HPCM')}, with both changes.` : `${ms(v)}.`;
    else if (id === 'tiles512-1') {
      const o = t('overlap'), n = (files.t512 || {}).tiles;
      text = o ? `Decoding ${num(n) ? n : NA} tiles one after another is ${faster(o - v, o, 'the whole photo')}` +
        (v >= o ? ': the cost of tiling alone.' : ', with one worker and nothing in parallel.') : `${ms(v)}.`;
    } else if (id === 'tiles512-4') {
      const one = t('tiles512-1'), o = t('overlap');
      const parts = [one && `${times(one / v)} as fast as 1 worker on the same tiles`, o && `${times(o / v)} as fast as the whole-photo decoder`].filter(Boolean);
      text = (parts.length ? `${parts.join(', and ')}.` + (one && one / v < 3 ? ' The 4 workers share one GPU, so the gain is far from 4x.' : '') : `${ms(v)}.`) +
        " Its pixels match the 1-worker decode of the same tiled file exactly, not Stock HPCM's.";
    } else if (id === 'tiles256-4') {
      const q = t('tiles512-4'), f = files.t256 || {};
      const extra = num(f.bytes) && num(wholeBytes) && wholeBytes > 0 ? `; the 256 px file is ${signed(100 * (f.bytes - wholeBytes) / wholeBytes)}% larger than the whole file` : '';
      text = `${num(f.tiles) ? f.tiles : NA} smaller tiles on 4 workers: ${ms(v)}${q ? ` against ${ms(q)} with 512 px tiles` : ''}${extra}.`;
    } else if (id === 'fp16') {
      const o = t('overlap'), op = R.overlap && R.overlap.psnr_db;
      text = o ? `${faster(o - v, o, '+ CPU/GPU overlap')}, but not bit-exact` + (num(op) && num(r.psnr_db) ? `: PSNR changes by ${signed(r.psnr_db - op, 5)} dB.` : '.') : `${ms(v)}; not bit-exact.`;
    }
    out.push(`<li><b>${esc(LABEL[id])}.</b> ${text}</li>`);
  }
  return out.join('');
}

function drawWhy() {
  const body = $('#why-body'), race = shown && !job && timed(shown).length ? shown : null;
  $('#why-sub').textContent = !race ? '' : race.partial ? 'This race stopped early: no instrumented pass ran, and the sentences use the rungs it measured.'
    : `Timelines: one ${(race.anatomy && race.anatomy.label) || ANATOMY}. The sentences use the timed results above.`;
  if (!race) {
    body.innerHTML = `<p class="muted">${job && job.kind === 'race' ? 'The phase timelines and one reason per rung appear when this race is saved.'
      : mode === 'live' ? 'Race a photo above; its phase timelines and one reason per rung appear here.' : 'This session has no race.'}</p>`;
    return;
  }
  const a = race.anatomy || {}, whole = Array.isArray(a.whole) ? a.whole : null, tiles = Array.isArray(a['tiles512-4']) ? a['tiles512-4'] : null;
  const T = Math.max(1, ...[...(whole || []), ...(tiles || [])].map(x => x[4]).filter(num));
  const legend = `<p class="legend">${PHASES.map(([k, name]) => `<span><i class="ph-${k}"></i>${name}</span>`).join('')}</p>`;
  let tls = '';
  if (race.partial) tls = `<p class="muted">Phase timelines: ${NA}.</p>`;
  else if (whole) {
    const end = Math.max(...whole.map(x => x[4])), cpu = whole.filter(x => x[0] === 'rans').reduce((s, x) => s + x[4] - x[3], 0);
    tls += timeline('Whole photo, the + CPU/GPU overlap decoder', `CPU entropy decoding takes ${ms(cpu)} of the ${ms(end)} pass; the GPU phases take the rest.`, whole, ['decoder'], T);
  } else tls += `<p class="muted">Whole-photo timeline: ${NA}${a.whole_error ? ` (${esc(a.whole_error)})` : ''}.</p>`;
  if (tiles) {
    const lanes = Math.max(...tiles.map(x => x[2]).filter(num)) + 1, n = new Set(tiles.map(x => x[1])).size;
    tls += timeline('512 px tiles, 4 workers', `${n} tiles on ${lanes} workers sharing one GPU; the worker lanes run at the same time.`, tiles,
      Array.from({length: lanes}, (_, k) => `worker ${k + 1}`), T);
  } else if (!race.partial && results(race)['tiles512-4']) tls += `<p class="muted">Tile timeline: ${NA}${a['tiles512-4_error'] ? ` (${esc(a['tiles512-4_error'])})` : ''}.</p>`;
  body.innerHTML = `<div class="tls">${race.partial ? '' : legend}${tls}</div><ul class="reasons">${reasons(race)}</ul>`;
}

// ---------- section 3: the Kodak throughput ladder ----------

function buildKodak() {
  $('#kruns').innerHTML = WORKERS.map(w => `<li class="rung krun" data-w="${w}"><button type="button" class="name">` +
    `${w === 1 ? '1 worker, one photo at a time' : w + ' workers'}</button><span class="ms"></span><span class="x"></span><span class="mark"></span><div class="track">${TRACK}</div></li>`).join('');
  for (const li of $$('#kruns .krun')) {
    const w = +li.dataset.w;
    krows[w] = {li, name: $('.name', li), ms: $('.ms', li), x: $('.x', li), mark: $('.mark', li), bar: $('.bar', li), ref: $('.ref', li)};
    krows[w].name.onclick = () => { kSel = w; layoutKodak(); paintKodak(kclock); };
  }
}

function kodakTip(ref) {
  const P = evidence && evidence.kodak && evidence.kodak.processes;
  const x3 = v => v.toFixed(3) + 'x';  // the Kodak ranges are narrower than 0.01x
  return `${CAMPAIGN}: median of ${num(P) ? P + ' runs' : 'the repeated runs'} on Kodak (reporting split): ${x3(ref.median)} the serial throughput` +
    (num(ref.min) && num(ref.max) ? ` (range ${x3(ref.min)} to ${x3(ref.max)})` : '') + '; tick = this serial time divided by it';
}

function layoutKodak() {
  const runs = Object.fromEntries(((kshown && kshown.runs) || []).map(r => [r.workers, r])), serial = runs[1];
  kscale = Math.max(1, ...Object.values(runs).map(r => r.wall_ms).filter(num)) * 1.04;
  const lead = fastest(Object.values(runs).filter(r => num(r.wall_ms)).map(r => ({id: r.workers, ms: r.wall_ms})));
  for (const w of WORKERS) {
    const r = runs[w], el = krows[w], n = r && Array.isArray(r.photos) ? r.photos.length : 0;
    el.li.classList.toggle('sel', w === kSel);
    el.li.classList.toggle('off', !r && w !== krunning);
    el.name.setAttribute('aria-pressed', String(w === kSel));
    setHTML(el.mark, w === krunning ? icon('spinner', 'measuring now') : !r || !num(r.identical) ? ''
      : r.identical === n ? icon('check', `${n} of ${n} identical to the serial decode`) : icon('cross', `${r.identical} of ${n} identical to the serial decode`));
    const ref = w > 1 && kshown && kshown.reference && kshown.reference[w];
    const tick = ref && num(ref.median) && ref.median > 0 && serial && num(serial.wall_ms);
    setRef(el.ref, tick ? kodakTip(ref) : '', tick ? pct(serial.wall_ms / ref.median, kscale) : '');
    el.x.textContent = w > 1 && r && serial && num(r.wall_ms) && num(serial.wall_ms) ? times(serial.wall_ms / r.wall_ms) : '';
    el.lead = !!lead && lead.id === w;
    el.run = r;
  }
  const run = runs[kSel], photos = (run && run.photos) || [], saved = !(kshown && kshown.partial);  // a running job has saved no thumbnails yet
  setHTML($('#kgrid'), (photos.length ? photos : Array.from({length: 24}, () => ({}))).map(p =>
    `<div class="cell">${saved && p.thumb ? `<img alt="Kodak ${esc(p.id)}" src="${esc(url(p.thumb))}">` : ''}</div>`).join(''));
}

function paintKodak(t) {
  kclock = t;
  for (const w of WORKERS) {
    const el = krows[w], r = el.run, ok = r && num(r.wall_ms);
    el.ms.textContent = ok ? secs(Math.min(t, r.wall_ms)) : w === krunning ? 'measuring' : '';
    el.bar.style.width = ok ? pct(Math.min(t, r.wall_ms), kscale) : '0';
    el.li.classList.toggle('lead', !!ok && el.lead && t >= r.wall_ms);
  }
  const run = krows[kSel] && krows[kSel].run, cells = $$('#kgrid .cell');
  ((run && run.photos) || []).forEach((p, i) => {
    const on = p.end_ms <= t;
    if (!cells[i]) return;
    cells[i].classList.toggle('on', on);
    cells[i].classList.toggle('busy', !on && p.start_ms <= t);
  });
}

function kfinale(on) {
  const runs = (kshown && kshown.runs) || [], serial = runs.find(r => r.workers === 1);
  const best = fastest(runs.filter(r => r.workers > 1 && num(r.wall_ms)).map(r => ({...r, ms: r.wall_ms})));
  if (!serial && on && !job) {
    $('#ksaid').textContent = mode === 'live' ? 'Run the 24 Kodak photos to compare one worker with 2, 3 and 4.' : 'This session has no Kodak run.';
    return;
  }
  if (!on || !serial || job) { $('#ksaid').textContent = ''; return; }
  const by = w => runs.find(r => r.workers === w), n = serial.photos ? serial.photos.length : NA;
  const same = runs.every(r => num(r.identical) && r.photos && r.identical === r.photos.length);
  let text = best ? `On this run, ${best.workers} workers decoded the ${n} photos in ${secs(best.wall_ms)} against ${secs(serial.wall_ms)} one at a time: ` +
    `${times(serial.wall_ms / best.wall_ms)} the throughput.` : `One worker decoded the ${n} photos in ${secs(serial.wall_ms)}.`;
  if (by(3) && by(4)) {
    const d = 100 * (by(3).wall_ms - by(4).wall_ms) / by(3).wall_ms;
    text += ` From 3 to 4 workers the time ${d >= 0 ? 'fell' : 'rose'} by ${Math.abs(d).toFixed(1)}%.`;
  }
  text += same ? ` Every worker count gave the serial decode's exact pixels for all ${n} photos.`
    : ` Identical to the serial decode: ${runs.map(r => `${r.workers} ${r.workers === 1 ? 'worker' : 'workers'} ${num(r.identical) ? r.identical : NA}`).join(', ')}.`;
  text += mode === 'live' && kFresh ? ' Measured just now on this GPU, one worker count at a time, replayed side by side.'
    : ' Replayed from the saved session, one worker count at a time, side by side.';
  $('#ksaid').textContent = text;
}

function replayKodak() {
  const T = Math.max(0, ...((kshown && kshown.runs) || []).map(r => r.wall_ms).filter(num));
  if (!T || job) return;
  kfinale(false);
  note('kodak', slowNote());
  play(T, paintKodak, () => {
    kclock = Infinity;
    note('kodak', '');
    kfinale(true);
    kFresh = false;  // "just now" holds for the first replay only
  });
}

// ---------- jobs (live mode) ----------

// Kodak job step labels from hpcm_demo/ladder.py: 'Serial decode of the 24 photos', then '2 workers', ...
const workersOf = label => /^Serial/.test(label) ? 1 : +((label.match(/^(\d) workers?$/) || [])[1]) || null;

function jobStatus(j) {
  const run = j.steps.find(s => s.state === 'running');
  if (j.kind === 'prepare') return `Preparing ${pick ? pick.stem : 'the photo'}${run ? ': ' + run.label : ''}`;
  if (j.kind === 'race') {
    const want = (j.body && j.body.rungs) || IDS, id = run && IDS.find(x => LABEL[x] === run.label), k = want.indexOf(id);
    if (k >= 0) return `Measuring rung ${k + 1} of ${want.length}: ${run.label}`;
    if (run && /instrumented/i.test(run.label)) return 'Instrumented pass for the phase timelines (not timed)';
    return run ? `Preparing the photo: ${run.label}` : 'Starting the race';
  }
  const w = run && workersOf(run.label);
  if (w) return w === 1 ? 'Decoding the 24 Kodak photos one at a time' : `Decoding the 24 Kodak photos on ${w} workers`;
  return run ? run.label : 'Starting the Kodak run';
}

function progress(j) {
  note(j.body ? j.kind : j.origin, j.prefix + jobStatus(j), false, true);
  if (!j.body) return;  // a job started elsewhere: its status line is all this page shows
  const run = j.steps.find(s => s.state === 'running');
  if (j.kind === 'kodak') {
    krunning = run ? workersOf(run.label) : null;
    kshown = {runs: j.partial.runs || [], reference: kshown && kshown.reference, partial: true};
    layoutKodak();
    paintKodak(Infinity);
    return;
  }
  if (j.kind === 'race') {
    running = (run && IDS.find(x => LABEL[x] === run.label)) || null;
    shown = {photo: {dataset: pick.dataset, stem: pick.stem, hw: pick.hw, files: {}}, rungs: j.partial.rungs || [], seams: [], partial: true};
    layoutLadder();
    paintLadder(Infinity);
  }
  layoutPhoto();
}

async function start(body) {
  if (job) return;
  job = {kind: body.kind, state: 'starting', steps: [], partial: {}};  // locks the buttons until the POST answers
  controls();
  let res, out = {};
  try {
    res = await fetch('/api/jobs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    out = await res.json().catch(() => ({}));
  } catch (e) {
    out = {error: e.message};
  }
  job = null;
  controls();
  if (!res) return note(body.kind, `Could not reach the demo server: ${out.error}`, true);
  if (res.status === 409) {
    const busy = 'Another job is already running on the GPU, so nothing new was started.';
    note(body.kind, busy, true);
    if (out.id) await follow(out.id, null, body.kind, busy + ' Running now: ');  // the sentence stays until that job ends
    return;
  }
  if (res.status === 503) return note(body.kind, 'The GPU is held by another program, so nothing was measured. Saved results stay on screen.', true);
  if (res.status !== 202) return note(body.kind, `The request was refused: ${out.error || 'HTTP ' + res.status}`, true);
  await follow(out.id, body);
}

// body: the request this page made, or null for a job started elsewhere (then origin is the status line to use)
async function follow(id, body, origin = null, prefix = '') {
  stop();
  job = {id, body, origin, prefix, kind: body ? body.kind : null, state: 'running', steps: [], partial: {}};
  document.body.classList.add('busy');
  $('#rungs').classList.toggle('live', job.kind === 'race');
  controls();
  if (body && body.kind === 'race') { finale(false); drawWhy(); }
  let misses = 0;
  while (job.state === 'running') {
    try {
      Object.assign(job, await getJSON('/api/jobs/' + encodeURIComponent(id)));
      misses = 0;
    } catch (e) {
      if (++misses >= 5) { job.state = 'failed'; job.error = `lost contact with the demo server (${e.message})`; }
    }
    progress(job);
    if (job.state === 'running') await wait(300);
  }
  const j = job;
  job = running = krunning = null;
  document.body.classList.remove('busy');
  $('#rungs').classList.remove('live');
  await finish(j);
  controls();
}

async function finish(j) {
  const what = {prepare: 'Preparing the photo', race: 'The race', kodak: 'The Kodak run'}[j.kind] || 'The job';
  const kept = j.body && j.kind === 'race' && (j.partial.rungs || []).length ? ' Rungs measured before the failure are kept on the ladder.' : '';
  const line = j.body ? j.kind : j.origin, failed = j.state === 'done' ? '' : `${what} failed: ${j.error || NA}.${kept}`;
  note(line, failed, !!failed);
  if (j.kind === 'prepare' && j.body) {
    layoutLadder();
    layoutPhoto();
    paint(Infinity);
    finale(true);
    return;
  }
  try {
    session = (await getJSON('/api/session')).session || {};
  } catch (e) {
    note(line, `${failed ? failed + ' ' : ''}Could not reload the session: ${e.message}`, true);  // keeps the failure in view
  }
  session.races = session.races || [];
  footer();
  if (j.kind === 'kodak' || !j.body) {
    kshown = session.kodak || kshown;
    kFresh = j.kind === 'kodak' && j.state === 'done' && !!j.body;
    layoutKodak();
    paintKodak(Infinity);
    kfinale(true);
    if (kFresh) replayKodak();
    if (j.body) return;
  }
  const i = pick ? lastIndex(session.races, r => r.photo && r.photo.dataset === pick.dataset && r.photo.stem === pick.stem) : -1;
  if (j.kind === 'race' && j.body && j.state === 'done' && i >= 0) {
    fresh = i;
    show(session.races[i], true);
  } else if (j.kind === 'race' && j.body) {
    layoutLadder();  // keep the partial results of a failed race on the ladder
    layoutPhoto();
    paint(Infinity);
    finale(false);
    drawWhy();
  } else show(i >= 0 ? session.races[i] : null);
  if (mode === 'live') drawThumbs();
}

function controls() {
  const live = mode === 'live';
  $('#go').hidden = $('#kgo').hidden = !live;
  $('#go').disabled = !!job || !pick || !IDS.some(id => ticks.has(id));
  $('#kgo').disabled = !!job;
  $('#replay').disabled = !!job || !shown || !!shown.partial || !timed(shown).some(r => r.img);
  $('#kreplay').disabled = !!job || !(kshown && !kshown.partial && kshown.runs && kshown.runs.length);
  $('#replay').className = $('#kreplay').className = live ? 'quiet' : 'primary';
  $('#thumbs').setAttribute('aria-busy', String(!!job));
  for (const el of Object.values(rows)) el.cb.disabled = ticksLocked();
}

// ---------- the photo picker ----------

function recorded(dataset) {
  const byStem = new Map();
  for (const r of session.races) if (r.photo && r.photo.dataset === dataset) byStem.set(r.photo.stem, r);
  return [...byStem.values()].map(r => {
    const img = (r.rungs.find(x => x.img) || {}).img;
    return {stem: r.photo.stem, hw: r.photo.hw, thumb: img ? url(img) : ''};
  });
}

function drawThumbs() {
  const el = $('#thumbs');
  if (!list.length) {
    el.innerHTML = `<p class="muted">${mode === 'live' ? `No ${DS[ds]} photos found.` : `This session has no race on a ${DS[ds]} photo.`}</p>`;
    return;
  }
  el.innerHTML = list.map((p, i) => `<button type="button" class="th" data-i="${i}" aria-pressed="${!!pick && pick.dataset === ds && pick.stem === p.stem}"` +
    ` title="${esc(p.stem)}${p.hw ? `, ${p.hw[1]} x ${p.hw[0]} px` : ''}">${p.thumb ? `<img src="${esc(p.thumb)}" alt="${esc(p.stem)}" loading="lazy">` : esc(p.stem)}</button>`).join('');
  const on = $('.th[aria-pressed="true"]', el);
  if (on) el.scrollTop = on.offsetTop - el.offsetTop - 2;
}

async function loadList() {
  const el = $('#thumbs'), want = ds;
  if (mode !== 'live') { list = recorded(ds); drawThumbs(); return; }
  el.innerHTML = `<p class="muted">${icon('spinner')}<span>Loading the ${DS[ds]} photos</span></p>`;
  try {
    const got = await getJSON('/api/photos?dataset=' + encodeURIComponent(ds));
    if (want !== ds) return;
    list = Array.isArray(got) ? got : [];
  } catch (e) {
    if (want === ds) el.innerHTML = `<p class="err">${icon('cross')}<span>Could not load the ${DS[ds]} photos: ${esc(e.message)}</span></p>`;
    return;
  }
  drawThumbs();
}

function choose(p) {
  if (job) return;  // the status line already names the running job
  pick = {dataset: ds, stem: p.stem, hw: p.hw};
  const i = lastIndex(session.races, r => r.photo && r.photo.dataset === ds && r.photo.stem === p.stem);
  show(i >= 0 ? session.races[i] : null, mode !== 'live');
  drawThumbs();
  if (mode === 'live') start({kind: 'prepare', dataset: ds, stem: p.stem});
}

function footer() {
  const m = session.meta || {};
  $('#note').textContent = m.note || '';
  $('#note').hidden = !m.note;
  const where = {live: 'Live: every pick and race runs on the GPU now', replay: 'Replay of a saved session',
    export: 'Offline export of a saved session'}[mode] || mode;
  const parts = [m.created && `latest recording ${String(m.created).replace('T', ' ')}`, m.gpu,
    m.checkpoint_sha256 && `checkpoint ${String(m.checkpoint_sha256).slice(0, 12)}`, m.source_revision && `revision ${String(m.source_revision).slice(0, 7)}`].filter(Boolean);
  $('#prov').textContent = `${where}.${parts.length ? ' ' + parts.join(', ') + '.' : ''}`;
  // A power-capped GPU silently runs slow; meta holds the latest recording's limits, null when unknown.
  const lim = m.gpu_power_limit_w, def = m.gpu_power_default_w, W = v => +v.toFixed(1) + ' W';
  const capped = num(lim) && num(def) && lim < def ? `GPU power-capped at ${W(lim)} (default ${W(def)}): these times are not representative.` : '';
  for (const id of ['#capped', '#kcapped']) { $(id).textContent = capped; $(id).hidden = !capped; }
  $('#power').textContent = num(lim) && num(def) ? `GPU power limit ${W(lim)}.` : '';
  $('#power').hidden = !$('#power').textContent;
}

async function init() {
  buildLadder();
  buildKodak();
  $('#go').innerHTML = icon('play') + 'Race the ticked rungs';
  $('#replay').innerHTML = icon('play') + 'Replay';
  $('#kgo').innerHTML = icon('play') + 'Run on the 24 Kodak photos';
  $('#kreplay').innerHTML = icon('play') + 'Replay';
  $('#go').onclick = () => start({kind: 'race', dataset: pick.dataset, stem: pick.stem, rungs: IDS.filter(id => ticks.has(id))});
  $('#replay').onclick = replayRace;
  $('#kgo').onclick = () => start({kind: 'kodak', workers: WORKERS});
  $('#kreplay').onclick = replayKodak;
  $('#thumbs').onclick = e => { const b = e.target.closest('.th'); if (b) choose(list[+b.dataset.i]); };
  $('#cost').onclick = e => {
    if (!e.target.closest('#zoom')) return;
    seamK = seamK >= 0 ? -1 : 0;
    layoutPhoto();
    paintPhoto(clock);
  };
  $('#frame').onclick = e => {
    const b = e.target.closest('[data-k]');
    if (b) { seamK = +b.dataset.k; layoutPhoto(); }
  };
  $$('[data-ds]').forEach(b => {
    b.onclick = () => {
      ds = b.dataset.ds;
      $$('[data-ds]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      loadList();
    };
  });
  $$('[data-rate]').forEach(b => {  // applies to the next replay, race or Kodak
    b.onclick = () => {
      rate = +b.dataset.rate;
      $$('[data-rate]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    };
  });
  document.addEventListener('keydown', e => {  // R replays the race: one key for the presenter
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || (e.key !== 'r' && e.key !== 'R')) return;
    e.preventDefault();
    replayRace();
  });
  let failed = '';
  try {
    if (window.DEMO) ({mode, session, evidence} = window.DEMO);
    else {
      const [s, e] = await Promise.all([getJSON('/api/session'), getJSON('/api/evidence')]);
      ({mode, session} = s);
      evidence = e;
    }
  } catch (err) {
    failed = `Could not load the recording: ${err.message}`;
  }
  session = session || {};
  session.races = Array.isArray(session.races) ? session.races : [];
  evidence = evidence || {};
  const last = session.races[session.races.length - 1];
  if (last && last.photo) {
    ds = last.photo.dataset;
    pick = {dataset: ds, stem: last.photo.stem, hw: last.photo.hw};
  }
  $$('[data-ds]').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.ds === ds)));
  footer();
  show(last || null);
  kshown = session.kodak || null;
  layoutKodak();
  paintKodak(Infinity);
  kfinale(true);
  controls();
  if (failed) note('race', failed, true);
  await loadList();
}

init();
