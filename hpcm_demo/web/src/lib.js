// Pure helpers for the decoder ladder page (recording format version 2). Every time shown comes from a saved
// recording or a running job's partial results; nothing here invents a number. Strings are page copy: change with care.

export const RUNGS = [['stock', 'Stock HPCM'], ['native', '+ native rANS decoder'], ['overlap', '+ CPU/GPU overlap'],
  ['tiles512-1', '+ split into 512 px tiles, 1 worker'], ['tiles512-4', '+ 4 workers on those tiles'],
  ['tiles256-4', '256 px tiles, 4 workers'], ['fp16', 'FP16 synthesis (changes pixels)']];
export const GROUPS = [['stock', 'native', 'overlap'], ['tiles512-1', 'tiles512-4', 'tiles256-4'], ['fp16']];  // by file and exactness scope
export const LABEL = Object.fromEntries(RUNGS);
export const IDS = RUNGS.map(r => r[0]);
export const DEFAULT_TICKS = ['stock', 'native', 'overlap', 'tiles512-1', 'tiles512-4'];
export const AGAINST = {stock: 'Stock HPCM', 'tiles512-1': 'the 1-worker decode of the same 512 px file',
  'tiles256-1': 'the serial decode of the same 256 px file'};
export const PHASES = [['hyper', 'hyperprior (GPU)'], ['prior', 'prior networks (GPU)'], ['rans', 'entropy decoding (CPU)'],
  ['synthesis', 'synthesis (GPU)']];
export const DS = {clic: 'CLIC', tecnick: 'Tecnick'};
export const WORKERS = [1, 2, 3, 4];
export const NA = 'not available';
export const LIVE = 'Measured just now, one decoder at a time on this GPU, replayed side by side.';
export const ANATOMY = 'instrumented pass, not the timed one';
export const CAMPAIGN = '2026-11-27 campaign';  // hpcm_demo/reference.py reads only the tiled-*-20261127-* and 20261127 aggregate reports
export const BUSY = 'Another job is already running on the GPU, so nothing new was started.';

export const num = x => typeof x === 'number' && Number.isFinite(x);
export const ms = v => num(v) ? (Math.abs(v) >= 100 ? Math.round(v) : v.toFixed(1)) + ' ms' : NA;
export const secs = v => num(v) ? (v / 1000).toFixed(2) + ' s' : NA;
export const db = (v, d) => num(v) ? v.toFixed(d) + ' dB' : NA;
export const pct = (v, T) => (100 * v / T).toFixed(3) + '%';
export const times = v => num(v) ? v.toFixed(2) + 'x' : NA;
export const signed = (v, d = 1) => (v < 0 ? '-' : '+') + Math.abs(v).toFixed(d);
export const bytes = v => num(v) ? v.toLocaleString('en-US') + ' bytes' : NA;
export const fileUrl = (mode, p) => mode === 'export' ? p : '/files/' + String(p).split('/').map(encodeURIComponent).join('/');
export const results = race => Object.fromEntries(((race && race.rungs) || []).map(r => [r.id, r]));
export const timed = race => ((race && race.rungs) || []).filter(r => !r.error && num(r.ms));
export const fastest = list => list.length ? list.reduce((a, b) => b.ms < a.ms ? b : a) : null;
export const lastIndex = (arr, f) => { for (let i = arr.length - 1; i >= 0; i--) if (f(arr[i])) return i; return -1; };
export const when = created => String(created).replace('T', ' ');

// ---------- the ladder ----------

export function refTip(r, dataset) {
  const ref = r && !r.error && r.reference;
  if (!ref || !num(ref.median_ms)) return '';  // the campaign did not time this rung or photo: no tick
  const n = ref.processes, set = DS[dataset] || dataset;
  return `${CAMPAIGN}: median of ${num(n) ? n : NA} ${n === 1 ? 'run' : 'runs'} on ${set}: ${ms(ref.median_ms)}` +
    (num(ref.min_ms) && num(ref.max_ms) ? ` (range ${ms(ref.min_ms)} to ${ms(ref.max_ms)})` : '') +
    (num(n) && n < 3 ? '; fewer than 3 processes, not a reported result' : '');
}

// [icon, accessible label] for a rung's exactness mark; stock and tiles512-1 are references and get none
export function mark(r) {
  if (!r) return null;
  if (r.error) return ['cross', 'failed'];
  if (r.id === 'fp16') return ['cross', 'not bit-exact'];
  const ex = r.exact || {}, who = AGAINST[ex.against] || ex.against;
  if (!ex.against) return null;
  return ex.equal === true ? ['check', 'bit-exact against ' + who] : ex.equal === false ? ['cross', 'not bit-exact against ' + who] : null;
}

// ---------- the photo panel ----------

export function verdict(r, race) {
  if (!r || r.error) return null;
  if (r.id === 'fp16') {
    const o = results(race).overlap;
    const other = o && num(o.psnr_db) && num(r.psnr_db)
      ? `${db(o.psnr_db, 4)} for + CPU/GPU overlap, a change of ${signed(r.psnr_db - o.psnr_db, 5)} dB` : `+ CPU/GPU overlap: ${NA}`;
    return {icon: 'cross', text: `Not bit-exact. PSNR against the source photo: ${db(r.psnr_db, 4)}, against ${other}.`};
  }
  if (r.id === 'stock') return {text: 'Reference decode: the native rANS and overlap rungs must reproduce its pixels exactly.'};
  if (r.id === 'tiles512-1') return {text: 'Reference decode of the 512 px tiled file: the 4-worker rung must reproduce its pixels exactly.'};
  const ex = r.exact || {}, who = AGAINST[ex.against] || ex.against;
  if (!who) return {text: `Exactness: ${NA}.`};
  if (ex.equal === true) return {icon: 'check', text: `Bit-exact against ${who}: torch.equal on the decoded image.`};
  if (ex.equal === false) return {icon: 'cross', text: `Not bit-exact against ${who}.`};
  return {text: `Exactness against ${who}: ${NA}${ex.reference_error ? ` (that decode failed: ${ex.reference_error})` : ''}.`};
}

export function cost(r, race, evidence) {
  if (!r || r.error || (r.file !== 't512' && r.file !== 't256')) return '';
  const size = r.file === 't512' ? 512 : 256, set = race.photo.dataset, f = race.photo.files || {};
  const w = f.whole || {}, t = f[r.file] || {};
  const whole = ['overlap', 'stock', 'native'].map(id => results(race)[id]).find(x => x && num(x.psnr_db));
  const more = num(w.bytes) && num(t.bytes) && w.bytes > 0 ? ` (${signed(100 * (t.bytes - w.bytes) / w.bytes)}%)` : '';
  const agg = evidence && evidence.tiles && evidence.tiles.datasets && evidence.tiles.datasets[set];
  const ts = agg && agg.tile_sizes && agg.tile_sizes[size];
  const bd = ts && num(ts.bd_rate_percent)
    ? `Over all ${num(agg.images) ? agg.images + ' ' : ''}${DS[set] || set} photos, ${size} px tiles cost ${signed(ts.bd_rate_percent)}% BD-rate (more bits at equal quality).`
    : `BD-rate of ${size} px tiles: ${NA}${ts && ts.bd_rate_undefined ? ' (' + ts.bd_rate_undefined + ')' : ''}.`;
  return `Tiling makes a different file: ${num(t.tiles) ? t.tiles + ' tiles, ' : ''}${bytes(t.bytes)} against ${bytes(w.bytes)} whole${more}; ` +
    `PSNR ${db(r.psnr_db, 2)} against ${whole ? db(whole.psnr_db, 2) : NA}. ${bd}`;
}

export function sentence(fresh, meta) {
  if (fresh) return LIVE;
  const m = meta || {};  // load_session keeps only the latest run's meta
  return `Measured one decoder at a time${m.gpu ? ' on ' + m.gpu : ''}, replayed side by side` +
    (m.created ? `; latest recording ${when(m.created)}.` : '.');
}

// Exactness is scoped to the file: the whole-file rungs match Stock HPCM's pixels; a tiled rung matches only the
// serial decode of its own tiled file, which is a different file with a byte and PSNR cost.
// Each line is [lead, rung label, rest].
export function winners(race) {
  const list = timed(race);
  const exactOf = r => (r.exact || {}).equal === true;
  const st = list.find(r => r.id === 'stock'), all = fastest(list);
  const same = fastest(list.filter(r => r.file === 'whole' && (r.id === 'stock' || exactOf(r))));
  const tiled = fastest(list.filter(r => r.file !== 'whole' && (r.id === 'tiles512-1' || exactOf(r))));
  const lines = [];
  if (same) lines.push(['Same file, bit-exact with Stock HPCM: ', LABEL[same.id], `, ${ms(same.ms)}${st && st !== same ? ` (Stock HPCM ${ms(st.ms)})` : ''}.`]);
  if (tiled) {
    const f = race.photo.files || {}, w = (f.whole || {}).bytes, b = (f[tiled.file] || {}).bytes, wp = same && same.psnr_db;
    const costs = [num(w) && num(b) && w > 0 && `${signed(100 * (b - w) / w)}% bytes`,
      num(wp) && num(tiled.psnr_db) && `${signed(tiled.psnr_db - wp, 2)} dB PSNR`].filter(Boolean);
    lines.push(['Tiled file: ', LABEL[tiled.id], `, ${ms(tiled.ms)}, ${tiled.id === 'tiles512-1' ? 'the serial decode of that file'
      : 'bit-exact with the serial decode of that file'}${costs.length ? `; the file costs ${costs.join(' and ')}` : ''}.`]);
  }
  if (all !== same && all !== tiled) lines.push(['Fastest overall: ', LABEL[all.id], `, ${ms(all.ms)}.`]);
  return lines;
}

// ---------- section 2: why each rung is faster, or not ----------

export function axis(T) {
  const step = [10, 20, 50, 100, 200, 500, 1000, 2000].find(s => T / s <= 7) || 5000;
  const out = [];
  for (let v = 0; v <= T * 0.96; v += step) out.push(v);
  return out;
}

// One {label, text, err} per raced rung, computed from the timed results.
export function reasons(race) {
  const R = results(race), t = id => R[id] && !R[id].error && num(R[id].ms) ? R[id].ms : null;
  const files = race.photo.files || {}, wholeBytes = (files.whole || {}).bytes;
  const faster = (d, base, what) => d >= 0 ? `${ms(d)} (${(100 * d / base).toFixed(1)}%) faster than ${what}` : `${ms(-d)} (${(-100 * d / base).toFixed(1)}%) slower than ${what}`;
  const out = [];
  for (const id of IDS) {
    const r = R[id], v = t(id);
    if (!r) continue;
    let text, err = false;
    if (r.error) { text = `Failed on this run: ${r.error}`; err = true; }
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
    out.push({id, label: LABEL[id], text, err});
  }
  return out;
}

// ---------- section 3: the Kodak throughput ladder ----------

export function kodakTip(ref, evidence) {
  const P = evidence && evidence.kodak && evidence.kodak.processes;
  const x3 = v => v.toFixed(3) + 'x';  // the Kodak ranges are narrower than 0.01x
  return `${CAMPAIGN}: median of ${num(P) ? P + ' runs' : 'the repeated runs'} on Kodak (reporting split): ${x3(ref.median)} the serial throughput` +
    (num(ref.min) && num(ref.max) ? ` (range ${x3(ref.min)} to ${x3(ref.max)})` : '') + '; tick = this serial time divided by it';
}

export function kodakSaid(kshown, fresh) {
  const runs = (kshown && kshown.runs) || [], serial = runs.find(r => r.workers === 1);
  const best = fastest(runs.filter(r => r.workers > 1 && num(r.wall_ms)).map(r => ({...r, ms: r.wall_ms})));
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
  text += fresh ? ' Measured just now on this GPU, one worker count at a time, replayed side by side.'
    : ' Replayed from the saved session, one worker count at a time, side by side.';
  return text;
}

// ---------- jobs ----------

// Kodak job step labels from hpcm_demo/ladder.py: 'Serial decode of the 24 photos', then '2 workers', ...
export const workersOf = label => /^Serial/.test(label) ? 1 : +((label.match(/^(\d) workers?$/) || [])[1]) || null;

export function jobStatus(j, pick) {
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

// GPU power: a capped GPU silently runs slow. meta holds the latest recording's limits, null when unknown.
export function power(meta) {
  const lim = meta && meta.gpu_power_limit_w, def = meta && meta.gpu_power_default_w, W = v => +v.toFixed(1) + ' W';
  return {
    capped: num(lim) && num(def) && lim < def ? `GPU power-capped at ${W(lim)} (default ${W(def)}): these times are not representative.` : '',
    line: num(lim) && num(def) ? `GPU power limit ${W(lim)}.` : '',
  };
}

export function provenance(mode, meta) {
  const m = meta || {};
  const where = {live: 'Live: every pick and race runs on the GPU now', replay: 'Replay of a saved session',
    export: 'Offline export of a saved session'}[mode] || mode;
  const parts = [m.created && `latest recording ${when(m.created)}`, m.gpu,
    m.checkpoint_sha256 && `checkpoint ${String(m.checkpoint_sha256).slice(0, 12)}`, m.source_revision && `revision ${String(m.source_revision).slice(0, 7)}`].filter(Boolean);
  return `${where}.${parts.length ? ' ' + parts.join(', ') + '.' : ''}`;
}
