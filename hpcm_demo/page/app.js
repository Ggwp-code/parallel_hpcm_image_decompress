'use strict';
// Player for the live parallel decoding demo: plays recorded real runs (recording format version 1)
// side by side on one shared clock at real speed. No timing on this page is invented: every time is from the recording.

const PHASES = {hyper: ['hyperprior', '#CC79A7'], prior: ['prior', '#0072B2'], rans: ['rANS', '#D55E00'],
  synthesis: ['synthesis', '#009E73']};
const SERIAL = '#999999', SLATE = '#2D4A62', CONTROL = '#C9CED4';
const NA = 'not available';
const LIVE_SENTENCE = 'Both runs were measured live just now, one after the other on this GPU, and are shown side by side on a shared clock.';
const CONTROLS = /^(upstream-serial|native-serial|processes-\d+)$/;
const DATASETS = {clic: 'CLIC', tecnick: 'Tecnick', kodak: 'Kodak'};

let mode = 'replay', session = {}, evidence = {kodak: null, tiles: null}, busy = false;
let act = 0, anim = null, view = {}, split = 'reporting';
let fresh = null;  // the act whose recording came back from a Run click (HTTP 200) on this page; only it is "just now"

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = s => String(s).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const num = x => typeof x === 'number' && Number.isFinite(x);
const isRange = r => !!r && num(r.median) && num(r.min) && num(r.max) && r.median > 0;
const url = p => mode === 'export' ? p : '/files/' + String(p).split('/').map(encodeURIComponent).join('/');
const src = p => esc(url(p));
const secs = ms => (ms / 1000).toFixed(2) + ' s';
const pct = (v, T) => (100 * v / T).toFixed(3) + '%';
const fx = v => v.toFixed(2) + 'x';
const val = x => num(x) ? x : NA;  // never print a literal "undefined"
const records = n => `FAILED (${n} ${n === 1 ? 'record' : 'records'})`;
const failText = v => {
  const n = Array.isArray(v.failures) ? v.failures.length : 0;
  return (n ? records(n) : 'FAILED') + (v.invalid ? ': ' + esc(v.invalid) : '');
};
const muted = (list, kind = 'Warning') => (Array.isArray(list) ? list : []).map(w => `<p class="muted">${kind}: ${esc(w)}</p>`).join('');
// lane count from the recording, else from the worker ids it holds; 0 means no lanes can be drawn
const laneCount = (workers, ids) => num(workers) ? workers : Math.max(-1, ...ids.filter(num)) + 1;
const sections = () => $$('main > section');

async function getJSON(path) {
  const r = await fetch(path, {cache: 'no-store'});
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

function say(text, progress = false) {
  const s = $('#status');
  s.textContent = text;
  s.hidden = !text;
  s.classList.toggle('progress', progress);
}

// ---------- shared clock ----------

function stop() {
  if (anim) cancelAnimationFrame(anim.raf);
  anim = null;
}

function play(T, tick, done) {
  stop();
  const a = anim = {t0: performance.now()};
  const frame = now => {
    if (anim !== a) return;
    const t = Math.min(Math.max(now - a.t0, 0), T);
    tick(t);
    if (t < T) a.raf = requestAnimationFrame(frame);
    else { anim = null; if (!busy) say(''); done(); }  // a fallback note lasts only for its replay
  };
  tick(0);
  a.raf = requestAnimationFrame(frame);
}

function axisStep(T) {
  return [100, 200, 500, 1000, 2000, 5000, 10000].find(s => T / s <= 6) || 20000;
}

// labels: one per lane; bars: {lane, a, b, color?, cls?} in ms on the shared clock of length T
function lanes(labels, bars, T, legend) {
  if (!labels.length) return `<p class="muted">worker lanes ${NA}</p>`;
  const n = labels.length, step = axisStep(T);
  const ticks = [];
  for (let v = 0; v < T * 0.97; v += step) ticks.push(`<span style="left:${pct(v, T)}">${(v / 1000).toFixed(step < 1000 ? 1 : 0)} s</span>`);
  const rows = labels.map((_, k) => `<b style="top:${(100 * k / n).toFixed(3)}%"></b>`).join('');
  const marks = bars.map(b => `<i class="${b.cls || ''}" style="left:${pct(b.a, T)};width:${pct(Math.max(b.b - b.a, 0), T)};` +
    `top:${(100 * b.lane / n).toFixed(3)}%${b.color ? ';background:' + b.color : ''}"></i>`).join('');
  return `<div class="lanes" style="--n:${n}">
      <div class="names">${labels.map(l => `<span>${esc(l)}</span>`).join('')}</div>
      <div class="track">${rows}<div class="bars">${marks}</div><div class="head"></div></div>
      <div></div><div class="axis">${ticks.join('')}</div>
      ${legend ? `<div></div><div class="legend">${legend}</div>` : ''}
    </div>`;
}

function sweep(panel, t, T) {
  $('.bars', panel).style.clipPath = `inset(0 ${(100 - 100 * t / T).toFixed(3)}% 0 0)`;
  $('.head', panel).style.left = pct(t, T);
}

function empty(el, what) {
  el.innerHTML = `<div class="empty"><p class="na">${NA}</p><p>${mode === 'live'
    ? `No ${what} recording in this session yet. Press Run ${what} to measure it on the GPU.`
    : `This recording has no ${what} act.`}</p></div>`;
}

// Replay and export never claim "just now". load_session keeps only the newest run's meta, so the time is
// stated as the session's latest recording, which stays true when the other act was recorded later.
function sentence(which) {
  if (mode === 'live' && fresh === which) return LIVE_SENTENCE;
  const m = session.meta || {};
  return `Both runs were measured${m.gpu ? ' on ' + esc(m.gpu) : ''}, one after the other, and are shown side by side on a shared clock.` +
    (m.created ? ` Latest recording in this session: ${esc(String(m.created).replace('T', ' '))}.` : '');
}

// counts: [[name, N]]. States the real process count and never lets fewer than 3 read as a reported result.
function procLabel(counts) {
  const count = c => num(c) ? `${c} fresh ${c === 1 ? 'process' : 'processes'}` : `fresh processes ${NA}`;
  const same = counts.every(([, c]) => c === counts[0][1]);
  const head = same ? count(counts[0][1]) : counts.map(([name, c]) => `${name}: ${count(c)}`).join(', ');
  const warn = counts.some(([, c]) => !num(c)) ? `process count ${NA}: not a reported result`
    : counts.some(([, c]) => c < 3) ? 'fewer than 3 processes: not a reported result' : '';
  return `<p class="label">${esc(head)}; repeated measurements; not this live run</p>` + (warn ? `<p class="warn">${warn}</p>` : '');
}

// ---------- Act 1: the race ----------

function renderRace(el) {
  const r = session.race;
  const ok = r && r.serial_wall_ms > 0 && r.parallel_wall_ms > 0 && Array.isArray(r.photos) && r.photos.length &&
    r.photos.every(p => Array.isArray(p.serial) && Array.isArray(p.parallel));
  if (!ok) return empty(el, 'race');
  const n = r.photos.length, T = Math.max(r.serial_wall_ms, r.parallel_wall_ms);
  const lanesN = laneCount(r.workers, r.photos.map(p => p.worker));
  const grid = r.photos.map(p => `<div class="slot"><span>${esc(p.id == null ? '' : p.id)}</span><img alt="" src="${src(p.thumb)}"></div>`).join('');
  const meter = `<p class="meter"><b class="clock">0.00 s</b><span class="count">0/${n}</span><span class="fin"></span></p>`;
  const serialBars = r.photos.map(p => ({lane: 0, a: p.serial[0], b: p.serial[1], color: SERIAL, cls: 'edge'}));
  const phaseBars = (r.phases || []).map(([ph, , w, a, b]) => ({lane: w, a, b, color: (PHASES[ph] || [0, '#555'])[1]}));
  const photoEdges = r.photos.filter(p => num(p.worker)).map(p => ({lane: p.worker, a: p.parallel[0], b: p.parallel[1], cls: 'edge'}));
  const phaseLegend = Object.values(PHASES).map(([name, c]) => `<span><i style="background:${c}"></i>${name}</span>`).join('');
  const workerNames = Array.from({length: lanesN}, (_, k) => `worker ${k + 1}`);
  const ips = ms => (n / (ms / 1000)).toFixed(2) + ' img/s';
  el.innerHTML = `
    <p class="sub">${n} Kodak photos, decoded both ways. Outlined slots are being decoded; a photo appears when its decode ends.</p>
    <div class="duel">
      <div class="panel" data-side="serial">
        <h2>Serial: native-overlap, one photo at a time</h2>
        <div class="grid">${grid}</div>${meter}
        ${lanes(['serial'], serialBars, T, '<span><i style="background:' + SERIAL + '"></i>one bar per photo</span>')}
      </div>
      <div class="panel" data-side="parallel">
        <h2>Parallel: ${num(r.workers) ? r.workers + ' workers' : 'workers ' + NA}, same GPU</h2>
        <div class="grid">${grid}</div>${meter}
        ${lanes(workerNames, phaseBars.concat(photoEdges), T, phaseLegend)}
      </div>
    </div>
    <div class="end">
      <div class="result">
        <p><span>Serial</span> <b>${secs(r.serial_wall_ms)}</b> <span>${ips(r.serial_wall_ms)}</span></p>
        <p><span>Parallel</span> <b>${secs(r.parallel_wall_ms)}</b> <span>${ips(r.parallel_wall_ms)}</span></p>
        <p class="gain"><b>${fx(r.serial_wall_ms / r.parallel_wall_ms)}</b> <span>speedup on this run</span></p>
      </div>
      <p class="said">${sentence('race')}</p>
      <p class="check"><button type="button" class="primary" data-check>Check pixels</button><span class="verdict"></span></p>
    </div>`;
  $('[data-check]', el).onclick = () => pixels(el, r);
  const sides = $$('.panel', el).map(panel => ({panel, key: panel.dataset.side, slots: $$('.slot', panel),
    wall: panel.dataset.side === 'serial' ? r.serial_wall_ms : r.parallel_wall_ms}));
  play(T, t => {
    for (const s of sides) {
      let done = 0;
      r.photos.forEach((p, i) => {
        const [a, b] = p[s.key], on = b <= t;
        done += on;
        s.slots[i].classList.toggle('on', on);
        s.slots[i].classList.toggle('busy', a <= t && !on);
      });
      $('.clock', s.panel).textContent = secs(Math.min(t, s.wall));
      $('.count', s.panel).textContent = `${done}/${n}`;
      $('.fin', s.panel).textContent = t >= s.wall ? 'finished' : '';
      s.panel.classList.toggle('done', t >= s.wall);
      sweep(s.panel, t, T);
    }
  }, () => $('.end', el).classList.add('shown'));
}

function pixels(el, r) {
  view.pixels = !view.pixels;
  const panel = $('[data-side="parallel"]', el);
  $$('.slot', panel).forEach((slot, i) => {
    const p = r.photos[i];
    $('img', slot).src = url(view.pixels && p.diff ? p.diff : p.thumb);
    slot.classList.toggle('differs', view.pixels && p.identical === false);
  });
  panel.classList.toggle('diffs', view.pixels);
  $('[data-check]', el).textContent = view.pixels ? 'Show photos' : 'Check pixels';
  $('.verdict', el).innerHTML = !view.pixels ? '' : num(r.identical)
    // "50x" is the diff scale in hpcm_demo/measure.py: ((serial - parallel).abs() * 50).clamp(0, 1)
    ? `<b>${r.identical}/${r.photos.length} identical (torch.equal on the decoded tensors)</b>` +
      `<span>Right grid: |serial - parallel| per photo, amplified 50x. Black means no difference; the images only illustrate the check.</span>`
    : `<b>identity check ${NA}</b>`;
}

// ---------- Act 2: tiles ----------

function renderTiles(el) {
  const d = session.tiles;
  const ok = d && Array.isArray(d.hw) && d.hw.length === 2 && d.hw.every(v => v > 0) && d.whole && d.tiled &&
    d.whole.wall_ms > 0 && d.tiled.wall_ms > 0 &&
    Array.isArray(d.tiled.tiles);
  if (!ok) return empty(el, 'tiles');
  const [H, W] = d.hw, tiles = d.tiled.tiles, T = Math.max(d.whole.wall_ms, d.tiled.wall_ms);
  const lanesN = laneCount(d.workers, tiles.map(t => t.worker));
  const name = String(d.image || '').split('/').pop();
  const covers = tiles.map(t => `<div class="cover" style="left:${pct(t.left, W)};top:${pct(t.top, H)};` +
    `width:${pct(t.w, W)};height:${pct(t.h, H)}"><b>worker ${num(t.worker) ? t.worker + 1 : NA}</b></div>`).join('');
  const tileBars = tiles.map(t => ({lane: t.worker, a: t.start_ms, b: t.end_ms, color: SLATE, cls: 'edge'}));
  el.innerHTML = `
    <p class="sub">CLIC photo${name ? ' ' + esc(name) : ''}, ${W} x ${H} px. Each tile appears when its decode ends.</p>
    ${d.tiled.shape_ok === false ? '<p class="warn">The tiled output does not have the photo\'s dimensions.</p>' : ''}
    <div class="duel">
      <div class="panel" data-side="whole">
        <h2>Whole image: one decode</h2>
        <div class="frame" style="--ar:${W / H}"><img class="pic" alt="Whole-image decode" src="${src(d.whole.img)}"></div>
        <p class="meter"><b class="clock">0.00 s</b><span class="count"></span><span class="fin"></span></p>
        ${lanes(['whole'], [{lane: 0, a: 0, b: d.whole.wall_ms, color: SERIAL}], T, '')}
      </div>
      <div class="panel" data-side="tiled">
        <h2>Tiled: ${val(d.tile)} px tiles, ${num(d.workers) ? d.workers + ' workers' : 'workers ' + NA}, same GPU</h2>
        <div class="frame" style="--ar:${W / H}"><img class="pic on" alt="Tiled decode" src="${src(d.tiled.img)}">${covers}</div>
        <p class="meter"><b class="clock">0.00 s</b><span class="count">0/${tiles.length} tiles</span><span class="fin"></span></p>
        ${lanes(Array.from({length: lanesN}, (_, k) => `worker ${k + 1}`), tileBars, T, '')}
      </div>
    </div>
    <div class="end">
      <div class="result">
        <p><span>Whole</span> <b>${secs(d.whole.wall_ms)}</b></p>
        <p><span>Tiled</span> <b>${secs(d.tiled.wall_ms)}</b></p>
        <p class="gain"><b>${fx(d.whole.wall_ms / d.tiled.wall_ms)}</b> <span>speedup on this run</span></p>
        <p>${Array.isArray(d.seams) && d.seams.length
          ? '<button type="button" class="primary" data-seam>Zoom on a seam</button>' : `Seam crops ${NA}.`}</p>
      </div>
      <p class="said">${sentence('tiles')}</p>
    </div>
    <div class="seamview" hidden></div>`;
  const seamBtn = $('[data-seam]', el);
  if (seamBtn) seamBtn.onclick = () => showSeam(el, d, 0);
  const [whole, tiled] = $$('.panel', el);
  const coverEls = $$('.cover', tiled);
  play(T, t => {
    const wholeDone = t >= d.whole.wall_ms;
    $('.pic', whole).classList.toggle('on', wholeDone);
    $('.frame', whole).classList.toggle('busy', !wholeDone);
    $('.clock', whole).textContent = secs(Math.min(t, d.whole.wall_ms));
    $('.fin', whole).textContent = wholeDone ? 'finished' : '';
    whole.classList.toggle('done', wholeDone);
    let done = 0;
    tiles.forEach((tile, i) => {
      const on = tile.end_ms <= t;
      done += on;
      coverEls[i].classList.toggle('on', on);
      coverEls[i].classList.toggle('busy', tile.start_ms <= t && !on);
    });
    $('.clock', tiled).textContent = secs(Math.min(t, d.tiled.wall_ms));
    $('.count', tiled).textContent = `${done}/${tiles.length} tiles`;
    $('.fin', tiled).textContent = t >= d.tiled.wall_ms ? 'finished' : '';
    tiled.classList.toggle('done', t >= d.tiled.wall_ms);
    sweep(whole, t, T);
    sweep(tiled, t, T);
  }, () => $('.end', el).classList.add('shown'));
}

function showSeam(el, d, k) {
  stop();
  view.seam = true;
  const s = d.seams[k], [H, W] = d.hw, known = num(s.size) && num(s.x) && num(s.y);
  const size = s.size, left = Math.min(Math.max(s.x - size / 2, 0), Math.max(W - size, 0));
  const top = Math.min(Math.max(s.y - size / 2, 0), Math.max(H - size, 0));
  const at = pct(s.x - left, size);
  // without a recorded size the crop is scaled from the PNG's own width; boundary marks need the size, so they are left out
  const crop = (label, img) => `<figure><figcaption>${label}</figcaption>
      <div class="crop" style="--s:${known ? size : 0}"><img alt="${label} crop" src="${src(img)}"${known ? ''
        : ' onload="this.parentNode.style.setProperty(\'--s\', this.naturalWidth)"'}>${known
        ? `<i class="mark up" style="left:${at}"></i><i class="mark down" style="left:${at}"></i>` : ''}</div></figure>`;
  const w = d.whole, t = d.tiled;
  const bytes = x => num(x) ? x.toLocaleString('en-US') + ' bytes' : 'size ' + NA;
  const db = x => num(x) ? x.toFixed(2) + ' dB PSNR' : 'PSNR ' + NA;
  const dBytes = num(w.bytes) && num(t.bytes) ? ` (${t.bytes >= w.bytes ? '+' : ''}${(100 * (t.bytes - w.bytes) / w.bytes).toFixed(1)}%)` : '';
  const dDb = num(w.psnr_db) && num(t.psnr_db) ? ` (${t.psnr_db >= w.psnr_db ? '+' : ''}${(t.psnr_db - w.psnr_db).toFixed(2)} dB)` : '';
  const others = d.seams.length > 1 ? `<p class="pick">${d.seams.map((x, i) =>
    `<button type="button" data-k="${i}" aria-pressed="${i === k}">Boundary at x = ${val(x.x)}</button>`).join('')}</p>` : '';
  const sv = $('.seamview', el);
  sv.innerHTML = `
    <div class="pair">
      ${crop('Whole file', s.whole)}${crop('Tiled file', s.tiled)}
      <figure class="where"><figcaption>Where on the photo</figcaption>
        <div class="frame" style="--ar:${W / H}"><img class="pic on" alt="" src="${src(t.img)}">
          ${known ? `<i class="box" style="left:${pct(left, W)};top:${pct(top, H)};width:${pct(size, W)};height:${pct(size, H)}"></i>` : ''}</div>
        <p class="muted">${known ? size + ' px lossless PNG crops' : `Lossless PNG crops (crop size ${NA})`} across the tile boundary at x = ${val(s.x)}${known ? ' (marked)' : ''}, shown at up to 4x with no smoothing.</p>
        ${others}
      </figure>
    </div>
    <p class="cap">Whole file: ${bytes(w.bytes)}, ${db(w.psnr_db)}. Tiled file: ${bytes(t.bytes)}${dBytes}, ${db(t.psnr_db)}${dDb}.</p>
    <p class="cost">tiling is a different file: small rate and quality cost</p>`;
  $$('[data-k]', sv).forEach(b => { b.onclick = () => showSeam(el, d, +b.dataset.k); });
  $('.duel', el).hidden = true;
  $('.end', el).hidden = true;
  sv.hidden = false;
}

// ---------- Act 3: repeated-measurement results ----------

function kodakChart() {
  const agg = evidence && evidence.kodak;
  const seg = ['reporting', 'development'].map(s => `<button type="button" data-split="${s}" aria-pressed="${s === split}">` +
    `${s === 'reporting' ? 'reporting (held out)' : 'development (seen before)'}</button>`).join('');
  const head = `<figcaption><h3>Kodak: throughput speedup over serial-session</h3><p class="seg" role="group" aria-label="Kodak split">${seg}</p></figcaption>`;
  const sp = agg && agg.splits && agg.splits[split];
  if (!sp || !sp.variants || !Object.keys(sp.variants).length) return head + `<p class="na">${NA}</p>`;
  const rows = Object.entries(sp.variants).map(([name, v]) => {
    const kind = name === 'serial-session' ? 'baseline' : CONTROLS.test(name) ? 'control' : 'parallel';
    const failed = v.exact === false || Array.isArray(v.failures);
    return {name, v, kind, failed, ok: !failed && isRange(v.speedup_vs_serial)};
  });
  const rowH = 40, top = 48, L = 160, X0 = 172, BW = 318, Wd = 800, H = top + rows.length * rowH + 36;
  const xmax = Math.ceil(Math.max(1, ...rows.filter(r => r.ok).map(r => r.v.speedup_vs_serial.max)) * 4 + 0.6) / 4;
  const x = v => X0 + BW * v / xmax, bottom = top + rows.length * rowH;
  const C = [600, 692, 796];  // right edges of the speedup, img/s and p50 columns
  let g = '';
  for (let v = 0; v <= xmax + 1e-9; v += 0.25) {
    g += `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${bottom}"/>`;
    if (Math.abs(v * 2 - Math.round(v * 2)) < 1e-9) g += `<text class="tick" x="${x(v)}" y="${bottom + 18}" text-anchor="middle">${v.toFixed(1)}x</text>`;
  }
  const base = rows.find(r => r.name === 'serial-session');
  if (base && !base.failed) {
    g += `<line class="base" x1="${x(1)}" x2="${x(1)}" y1="${top - 10}" y2="${bottom}"/>` +
      `<text class="tick" x="${x(1) + 4}" y="${top - 14}">serial-session = 1.0x</text>`;
  }
  g +=
    ['speedup', 'img/s', 'p50 latency'].map((h, i) => `<text class="colh" x="${C[i]}" y="${top - 14}" text-anchor="end">${h}</text>`).join('');
  rows.forEach((r, i) => {
    const cy = top + i * rowH + rowH / 2, v = r.v;
    const tag = r.kind === 'baseline' ? 'baseline' : r.kind === 'control' ? 'control' : r.name === 'threads-4' ? 'the race in act 1' : '';
    g += `<text class="name ${r.kind}" x="${L}" y="${tag ? cy - 2 : cy + 5}" text-anchor="end">${esc(r.name)}</text>` +
      (tag ? `<text class="tag" x="${L}" y="${cy + 13}" text-anchor="end">${tag}</text>` : '');
    if (r.failed) {
      g += `<text class="fail" x="${X0 + 6}" y="${cy + 5}">${failText(v)}</text>`;
      return;
    }
    if (!r.ok) {
      g += `<text class="na" x="${X0 + 6}" y="${cy + 5}">speedup ${NA}</text>`;
    } else {
      const s = v.speedup_vs_serial, fill = r.kind === 'baseline' ? SERIAL : r.kind === 'control' ? CONTROL : SLATE;
      g += `<rect x="${X0}" y="${cy - 10}" width="${x(s.median) - X0}" height="20" fill="${fill}"/>` +
        `<line class="whisk" x1="${x(s.min)}" x2="${x(s.max)}" y1="${cy}" y2="${cy}"/>` +
        `<line class="whisk" x1="${x(s.min)}" x2="${x(s.min)}" y1="${cy - 6}" y2="${cy + 6}"/>` +
        `<line class="whisk" x1="${x(s.max)}" x2="${x(s.max)}" y1="${cy - 6}" y2="${cy + 6}"/>` +
        `<text class="val ${r.kind}" x="${C[0]}" y="${cy + 5}" text-anchor="end">${fx(s.median)}</text>`;
    }
    const tp = v.throughput_img_s, p50 = v.latency_p50_ms;
    g += `<text class="num ${r.kind}" x="${C[1]}" y="${cy + 5}" text-anchor="end">${isRange(tp) ? tp.median.toFixed(2) : NA}</text>` +
      `<text class="num ${r.kind}" x="${C[2]}" y="${cy + 5}" text-anchor="end">${isRange(p50) ? Math.round(p50.median) + ' ms' : NA}</text>`;
  });
  const notes = [`${num(sp.images) ? sp.images + ' photos' : 'photo count ' + NA} (${split === 'reporting' ? 'reporting split' : 'development split, seen before'}).` +
    ' Bar: median across processes; whisker: min to max. Grey bars are controls.'];
  if (agg.incomplete) notes.push('The aggregate is marked incomplete.');
  if (Array.isArray(agg.failures) && agg.failures.length) notes.push(`${records(agg.failures.length)} across processes.`);
  return head + procLabel([['Kodak', agg.processes]]) +
    `<svg viewBox="0 0 ${Wd} ${H}" role="img" aria-label="Kodak speedup per variant">${g}</svg>` +
    notes.map(t => `<p class="muted">${t}</p>`).join('') + muted(agg.warnings);
}

function tileChart() {
  const agg = evidence && evidence.tiles;
  const head = '<figcaption><h3>Tiles: speedup against file-size cost</h3></figcaption>';
  if (!agg || !agg.datasets || !Object.keys(agg.datasets).length) return head + `<p class="na">${NA}</p>`;
  const pts = [], notes = [];
  for (const [ds, d] of Object.entries(agg.datasets)) {
    for (const [ts, t] of Object.entries((d && d.tile_sizes) || {})) {
      const label = `${DATASETS[ds] || ds}, ${ts} px tiles${d.incomplete ? ' (incomplete)' : ''}`;
      const v = t && t.variants && t.variants['tiled-4'];
      if (!v) notes.push(`${esc(label)}: tiled-4 ${NA}`);
      else if (Array.isArray(v.failures) || v.exact === false) notes.push(`${esc(label)}: tiled-4 ${failText(v)}`);
      else if (!isRange(v.speedup_vs_whole)) notes.push(`${esc(label)}: speedup ${NA}`);
      else if (!num(t.bd_rate_percent)) notes.push(`${esc(label)}: BD-rate undefined: ${esc(t.bd_rate_undefined || 'no reason recorded')}; speedup ${fx(v.speedup_vs_whole.median)}`);
      else {
        const sp = v.speedup_vs_whole;
        pts.push({short: `${DATASETS[ds] || ds} ${ts}`, big: +ts >= 512, bd: t.bd_rate_percent, s: sp});
        notes.push(`${esc(label)}: ${fx(sp.median)} (min ${fx(sp.min)}, max ${fx(sp.max)}), BD-rate ${t.bd_rate_percent >= 0 ? '+' : ''}${t.bd_rate_percent.toFixed(1)}%`);
      }
    }
  }
  let svg = '';
  if (pts.length) {
    const Wd = 500, Hd = 336, X0 = 62, X1 = 476, Y0 = 20, Y1 = 274;
    const lo = Math.min(0, ...pts.map(p => p.bd)), hi = Math.max(1, ...pts.map(p => p.bd));
    const xs = [1, 2, 5, 10, 20, 50].find(s => (hi - lo) / s <= 6) || 100;
    const xmin = Math.floor(lo / xs) * xs, xmax = Math.ceil(hi * 1.12 / xs) * xs;
    const ymin = Math.floor(Math.min(0.9, ...pts.map(p => p.s.min)) * 10 - 0.5) / 10;
    const ymax = Math.ceil(Math.max(1.1, ...pts.map(p => p.s.max)) * 10 + 0.5) / 10;
    const x = v => X0 + (X1 - X0) * (v - xmin) / (xmax - xmin), y = v => Y1 - (Y1 - Y0) * (v - ymin) / (ymax - ymin);
    let g = '';
    for (let v = xmin; v <= xmax + 1e-9; v += xs) {
      g += `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="${Y0}" y2="${Y1}"/><text class="tick" x="${x(v)}" y="${Y1 + 18}" text-anchor="middle">${v}%</text>`;
    }
    for (let k = Math.round(ymin * 10); k <= Math.round(ymax * 10); k++) {
      g += `<line class="grid" x1="${X0}" x2="${X1}" y1="${y(k / 10)}" y2="${y(k / 10)}"/><text class="tick" x="${X0 - 6}" y="${y(k / 10) + 4}" text-anchor="end">${(k / 10).toFixed(1)}x</text>`;
    }
    g += `<line class="base" x1="${X0}" x2="${X1}" y1="${y(1)}" y2="${y(1)}"/>` +
      `<text class="axt" x="${(X0 + X1) / 2}" y="${Hd - 14}" text-anchor="middle">BD-rate cost, % (larger file at the same quality)</text>` +
      `<text class="axt" transform="translate(16 ${(Y0 + Y1) / 2}) rotate(-90)" text-anchor="middle">speedup vs whole (dashed: 1.0x)</text>`;
    for (const p of pts) {
      // label away from the dashed 1.0x line: above points that are faster, below points that are slower
      const px = x(p.bd), right = px < X1 - 90, ly = p.s.median >= 1 ? y(p.s.median) - 11 : y(p.s.median) + 24;
      g += `<line class="whisk" x1="${px}" x2="${px}" y1="${y(p.s.min)}" y2="${y(p.s.max)}"/>` +
        `<circle cx="${px}" cy="${y(p.s.median)}" r="7" class="${p.big ? 'pt' : 'pt hollow'}"/>` +
        `<text class="plabel" x="${right ? px + 8 : px - 8}" y="${ly}" text-anchor="${right ? 'start' : 'end'}">${esc(p.short)}</text>`;
    }
    svg = `<svg viewBox="0 0 ${Wd} ${Hd}" role="img" aria-label="Tile speedup against BD-rate cost">${g}</svg>`;
  }
  const sizes = Object.entries(agg.datasets).map(([ds, d]) => `${DATASETS[ds] || ds} ${val(d && d.images)}`).join(', ');
  const counts = Object.entries(agg.datasets).map(([ds, d]) => [DATASETS[ds] || ds, d && num(d.processes) ? d.processes : agg.processes]);
  notes.unshift(`tiled-4 (4 workers); photos: ${sizes}. ` +
    'Point: median; whisker: min to max. Filled: 512 px tiles; hollow: 256 px.');
  if (Array.isArray(agg.failures) && agg.failures.length) notes.push(`${records(agg.failures.length)} in this aggregate.`);
  const splitNotes = Object.entries(agg.datasets).filter(([, d]) => d && d.split_note)
    .map(([ds, d]) => `${DATASETS[ds] || ds}: ${d.split_note}`);
  return head + procLabel(counts) + (svg || `<p class="na">${NA}</p>`) + notes.map(t => `<p class="muted">${t}</p>`).join('') +
    muted(agg.warnings) + muted(splitNotes, 'Note');
}

function renderResults(el) {
  el.innerHTML = `<div class="charts"><figure class="chart">${kodakChart()}</figure><figure class="chart">${tileChart()}</figure></div>`;
  $$('[data-split]', el).forEach(b => {
    b.onclick = () => { split = b.dataset.split; renderResults(el); };
  });
}

// ---------- navigation and controls ----------

function show(i) {
  stop();
  if (!busy) say('');
  act = i;
  view = {};
  $$('.acts button').forEach((b, k) => b.setAttribute('aria-current', k === i ? 'step' : 'false'));
  sections().forEach((s, k) => { s.hidden = k !== i; });
  [renderRace, renderTiles, renderResults][i](sections()[i]);
}

function next() {
  if (anim) { anim.t0 = -Infinity; return; }  // finish the playback at once
  const el = sections()[act];
  if (act === 0 && session.race && !view.pixels && $('[data-check]', el)) return pixels(el, session.race);
  if (act === 1 && !view.seam && $('[data-seam]', el)) return showSeam(el, session.tiles, 0);
  if (act < 2) show(act + 1);
}

async function run(which) {
  if (mode !== 'live' || busy) return;
  show(which === 'race' ? 0 : 1);
  stop();
  busy = true;
  document.body.classList.add('busy');
  $$('header button').forEach(b => { b.disabled = true; });
  say(which === 'race' ? 'Measuring on the GPU: the serial pass, then the parallel pass.'
    : 'Measuring on the GPU: the whole decode, then the tiled decode.', true);
  let res = null, body = {};
  try {
    res = await fetch('/api/run/' + which, {method: 'POST'});
    body = await res.json().catch(() => ({}));
  } catch (err) {
    body = {error: err.message};
  }
  busy = false;
  document.body.classList.remove('busy');
  $$('header button').forEach(b => { b.disabled = false; });
  let note = '';
  fresh = null;
  if (res && res.ok && body.session) {
    session = body.session;
    fresh = which;
    meta();
  } else if (res && res.status === 503) {
    note = 'GPU busy (another job holds it); showing the last recording';
  } else if (res && res.status === 409) {
    note = 'A measurement is already running. Wait for it to finish, then press Run again.';
  } else {
    note = `The measurement failed: ${body.error || (res ? 'HTTP ' + res.status : 'no response')}. Showing the last recording.`;
  }
  show(act);
  say(note);
}

function meta() {
  const m = session.meta || {};
  $('#note').textContent = m.note || '';
  $('#note').hidden = !m.note;
  const where = {live: 'Live', replay: 'Replay of a saved recording', export: 'Offline export of a saved recording'}[mode] || mode;
  const parts = [m.created && `recorded ${m.created}`, m.gpu, m.checkpoint_sha256 && `checkpoint ${String(m.checkpoint_sha256).slice(0, 12)}`,
    m.source_revision && `revision ${String(m.source_revision).slice(0, 7)}`].filter(Boolean);
  $('#prov').textContent = `${where}${parts.length ? ': latest run ' + parts.join(', ') : ''}.`;
  $('#keys').textContent = `Keys: Space or Right next step, Left back${mode === 'live' ? ', R run' : ''}, P replay.`;
}

function replay() {
  if (!busy) show(act);
}

document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || busy) return;
  const k = e.key;
  if (k === ' ' || k === 'ArrowRight') next();
  else if (k === 'ArrowLeft') { if (act > 0) show(act - 1); }
  else if (k === 'r' || k === 'R') { if (act < 2) run(act === 0 ? 'race' : 'tiles'); }
  else if (k === 'p' || k === 'P') replay();
  else return;
  e.preventDefault();
});
// Space on a focused button would also click it on keyup; the presenter's Space means "next step" only.
document.addEventListener('keyup', e => { if (e.key === ' ') e.preventDefault(); });

async function init() {
  $$('.acts button').forEach(b => { b.onclick = () => { if (!busy) show(+b.dataset.act); }; });
  $$('.run').forEach(b => { b.onclick = () => run(b.dataset.run); });
  $('#replay').onclick = replay;
  let failed = '';
  try {
    if (window.DEMO) {
      ({mode, session, evidence} = window.DEMO);
    } else {
      const [s, e] = await Promise.all([getJSON('/api/session'), getJSON('/api/evidence')]);
      ({mode, session} = s);
      evidence = e;
    }
  } catch (err) {
    failed = `Could not load the recording: ${err.message}`;
  }
  session = session || {};
  evidence = evidence || {};
  fresh = null;
  $$('.run').forEach(b => { b.hidden = mode !== 'live'; });
  meta();
  show(0);
  say(failed);
}

init();
