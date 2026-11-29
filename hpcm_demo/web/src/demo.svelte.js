// Page state and the job flow. The winner lines, the Why section and the Kodak sentence are snapshots taken at the
// same moments as in the reviewed vanilla page (show, replay end, job start and end), not live derivations: for
// example a Kodak job must not blank the race's winner lines.
import {DEFAULT_TICKS, DS, IDS, LABEL, WORKERS, BUSY, NA, fastest, kodakSaid, jobStatus, lastIndex, results, timed,
  winners, sentence, workersOf, fileUrl} from './lib.js';

export const REDUCED = matchMedia('(prefers-reduced-motion: reduce)');
const wait = t => new Promise(r => setTimeout(r, t));

async function getJSON(path) {
  const r = await fetch(path, {cache: 'no-store'});
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `${path}: HTTP ${r.status}`);
  return body;
}

class Demo {
  mode = $state('replay');
  session = $state.raw({races: []});
  evidence = $state.raw({});
  ds = $state('clic');
  list = $state.raw([]);
  listState = $state.raw({loading: false, error: ''});
  pick = $state.raw(null);      // {dataset, stem, hw} of the chosen photo
  shown = $state.raw(null);     // the race on screen: a saved recording, or the running race job's partial results
  sel = $state(null);           // rung id shown in the photo panel
  ticks = $state.raw(new Set(DEFAULT_TICKS));
  job = $state.raw(null);       // the job this page is following
  fresh = $state(-1);           // index in session.races of the race measured by this page load: only it is "just now"
  kshown = $state.raw(null);
  kFresh = $state(false);
  kSel = $state(4);
  seamK = $state(-1);
  running = $state(null);       // rung id being measured right now
  krunning = $state(null);      // worker count being measured right now
  clock = $state(Infinity);     // shared replay clock in measured ms; Infinity = final state
  kclock = $state(Infinity);
  rate = $state(1);             // replay speed: 1 = real time; the clock still shows measured time
  status = $state.raw({race: null, kodak: null});  // {text, err, spin}
  win = $state.raw(null);       // {lines, said} or null
  why = $state.raw({race: null, pending: false});
  ksaid = $state('');
  #anim = null;

  url(p) { return fileUrl(this.mode, p); }
  ticksLocked() { return this.mode !== 'live' || (!!this.job && this.job.kind !== 'prepare'); }  // ticking is fine while a photo is prepared

  note(kind, text, err = false, spin = false) {
    this.status = {...this.status, [kind === 'kodak' ? 'kodak' : 'race']: text ? {text, err, spin} : null};
  }

  // ---------- shared clock ----------

  stop() {
    const a = this.#anim;
    if (!a) return;
    this.#anim = null;
    cancelAnimationFrame(a.raf);
    a.tick(a.T);
    a.done();
  }

  play(T, tick, done) {
    this.stop();
    if (REDUCED.matches) { tick(T); done(); return; }
    const a = this.#anim = {T, tick, done, t0: performance.now(), rate: this.rate};
    const frame = () => {
      if (this.#anim !== a) return;
      const t = Math.min((performance.now() - a.t0) * a.rate, T);
      tick(t);
      if (t < T) a.raf = requestAnimationFrame(frame);
      else { this.#anim = null; done(); }
    };
    tick(0);
    a.raf = requestAnimationFrame(frame);
  }

  slowNote() { return this.rate < 1 ? `Replayed ${Math.round(1 / this.rate)}x slower than real time (measured times unchanged)` : ''; }

  // ---------- the race ----------

  isFresh() { return this.mode === 'live' && this.fresh >= 0 && this.session.races[this.fresh] === this.shown; }

  finale(on) {
    const s = this.shown, list = timed(s);
    const show = on && list.length && !this.job && !s.partial && list.some(r => r.img);
    this.win = show ? {lines: winners(s), said: sentence(this.isFresh(), s.meta || this.session.meta)} : null;
  }

  drawWhy() {
    const race = this.shown && !this.job && timed(this.shown).length ? this.shown : null;
    this.why = {race, pending: !!this.job && this.job.kind === 'race'};
  }

  show(race, replay = false) {
    this.stop();
    this.shown = race;
    this.seamK = -1;
    if (race) this.ticks = new Set(race.rungs.map(r => r.id));
    const best = fastest(timed(race).filter(r => (r.exact || {}).equal === true)) || fastest(timed(race));  // the panel opens on the fastest bit-exact rung
    this.sel = best ? best.id : race && race.rungs[0] ? race.rungs[0].id : null;
    this.clock = Infinity;
    this.finale(true);
    this.drawWhy();
    if (replay) this.replayRace();
  }

  select(id) {
    this.sel = id;
    if (!this.shown || (results(this.shown)[id] || {}).file !== 't512') this.seamK = -1;
  }

  toggle(id, on) {
    const t = new Set(this.ticks);
    on ? t.add(id) : t.delete(id);
    this.ticks = t;
  }

  replayRace() {
    const s = this.shown, T = Math.max(0, ...timed(s).map(r => r.ms));
    if (!T || this.job || s.partial) return;
    this.seamK = -1;
    this.finale(false);
    this.note('race', this.slowNote());
    this.play(T, t => { this.clock = t; }, () => {
      this.clock = Infinity;
      this.note('race', '');
      this.finale(true);
      if (this.isFresh()) this.fresh = -1;  // "just now" holds for the first replay only
    });
  }

  // ---------- Kodak ----------

  kfinale(on) {
    const runs = (this.kshown && this.kshown.runs) || [], serial = runs.find(r => r.workers === 1);
    if (!serial && on && !this.job) {
      this.ksaid = this.mode === 'live' ? 'Run the 24 Kodak photos to compare one worker with 2, 3 and 4.' : 'This session has no Kodak run.';
      return;
    }
    this.ksaid = !on || !serial || this.job ? '' : kodakSaid(this.kshown, this.mode === 'live' && this.kFresh);
  }

  replayKodak() {
    const T = Math.max(0, ...((this.kshown && this.kshown.runs) || []).map(r => r.wall_ms).filter(Number.isFinite));
    if (!T || this.job) return;
    this.kfinale(false);
    this.note('kodak', this.slowNote());
    this.play(T, t => { this.kclock = t; }, () => {
      this.kclock = Infinity;
      this.note('kodak', '');
      this.kfinale(true);
      this.kFresh = false;  // "just now" holds for the first replay only
    });
  }

  // ---------- jobs (live mode) ----------

  progress(j) {
    this.note(j.body ? j.kind : j.origin, j.prefix + jobStatus(j, this.pick), false, true);
    if (!j.body) return;  // a job started elsewhere: its status line is all this page shows
    const run = j.steps.find(s => s.state === 'running');
    if (j.kind === 'kodak') {
      this.krunning = run ? workersOf(run.label) : null;
      this.kshown = {runs: j.partial.runs || [], reference: this.kshown && this.kshown.reference, partial: true};
      this.kclock = Infinity;
      return;
    }
    if (j.kind === 'race') {
      this.running = (run && IDS.find(x => LABEL[x] === run.label)) || null;
      const p = this.pick;
      this.shown = {photo: {dataset: p.dataset, stem: p.stem, hw: p.hw, files: {}}, rungs: j.partial.rungs || [], seams: [], partial: true};
      this.clock = Infinity;
    }
  }

  async start(body) {
    if (this.job) return;
    this.job = {kind: body.kind, state: 'starting', steps: [], partial: {}};  // locks the buttons until the POST answers
    let res, out = {};
    try {
      res = await fetch('/api/jobs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
      out = await res.json().catch(() => ({}));
    } catch (e) {
      out = {error: e.message};
    }
    this.job = null;
    if (!res) return this.note(body.kind, `Could not reach the demo server: ${out.error}`, true);
    if (res.status === 409) {
      this.note(body.kind, BUSY, true);
      if (out.id) await this.follow(out.id, null, body.kind, BUSY + ' Running now: ');  // the sentence stays until that job ends
      return;
    }
    if (res.status === 503) return this.note(body.kind, 'The GPU is held by another program, so nothing was measured. Saved results stay on screen.', true);
    if (res.status !== 202) return this.note(body.kind, `The request was refused: ${out.error || 'HTTP ' + res.status}`, true);
    await this.follow(out.id, body);
  }

  // body: the request this page made, or null for a job started elsewhere (then origin is the status line to use)
  async follow(id, body, origin = null, prefix = '') {
    this.stop();
    let j = this.job = {id, body, origin, prefix, kind: body ? body.kind : null, state: 'running', steps: [], partial: {}};
    if (body && body.kind === 'race') { this.finale(false); this.drawWhy(); }
    let misses = 0;
    while (j.state === 'running') {
      try {
        j = this.job = {...j, ...await getJSON('/api/jobs/' + encodeURIComponent(id))};
        misses = 0;
      } catch (e) {
        if (++misses >= 5) j = this.job = {...j, state: 'failed', error: `lost contact with the demo server (${e.message})`};
      }
      this.progress(j);
      if (j.state === 'running') await wait(300);
    }
    this.job = this.running = this.krunning = null;
    await this.finish(j);
  }

  async finish(j) {
    const what = {prepare: 'Preparing the photo', race: 'The race', kodak: 'The Kodak run'}[j.kind] || 'The job';
    const kept = j.body && j.kind === 'race' && (j.partial.rungs || []).length ? ' Rungs measured before the failure are kept on the ladder.' : '';
    const line = j.body ? j.kind : j.origin, failed = j.state === 'done' ? '' : `${what} failed: ${j.error || NA}.${kept}`;
    this.note(line, failed, !!failed);
    if (j.kind === 'prepare' && j.body) {
      this.clock = Infinity;
      this.finale(true);
      return;
    }
    let session = this.session;
    try {
      session = (await getJSON('/api/session')).session || {};
    } catch (e) {
      this.note(line, `${failed ? failed + ' ' : ''}Could not reload the session: ${e.message}`, true);  // keeps the failure in view
    }
    this.session = {...session, races: session.races || []};
    if (j.kind === 'kodak' || !j.body) {
      this.kshown = this.session.kodak || this.kshown;
      this.kFresh = j.kind === 'kodak' && j.state === 'done' && !!j.body;
      this.kclock = Infinity;
      this.kfinale(true);
      if (this.kFresh) this.replayKodak();
      if (j.body) return;
    }
    const p = this.pick, races = this.session.races;
    const i = p ? lastIndex(races, r => r.photo && r.photo.dataset === p.dataset && r.photo.stem === p.stem) : -1;
    if (j.kind === 'race' && j.body && j.state === 'done' && i >= 0) {
      this.fresh = i;
      this.show(races[i], true);
    } else if (j.kind === 'race' && j.body) {
      this.clock = Infinity;  // keep the partial results of a failed race on the ladder
      this.finale(false);
      this.drawWhy();
    } else this.show(i >= 0 ? races[i] : null);
  }

  race() { this.start({kind: 'race', dataset: this.pick.dataset, stem: this.pick.stem, rungs: IDS.filter(id => this.ticks.has(id))}); }
  kodak() { this.start({kind: 'kodak', workers: WORKERS}); }

  // ---------- the photo picker ----------

  recorded(dataset) {
    const byStem = new Map();
    for (const r of this.session.races) if (r.photo && r.photo.dataset === dataset) byStem.set(r.photo.stem, r);
    return [...byStem.values()].map(r => {
      const img = (r.rungs.find(x => x.img) || {}).img;
      return {stem: r.photo.stem, hw: r.photo.hw, thumb: img ? this.url(img) : ''};
    });
  }

  async loadList() {
    const want = this.ds;
    if (this.mode !== 'live') { this.list = this.recorded(want); this.listState = {loading: false, error: ''}; return; }
    this.listState = {loading: true, error: ''};
    try {
      const got = await getJSON('/api/photos?dataset=' + encodeURIComponent(want));
      if (want !== this.ds) return;
      this.list = Array.isArray(got) ? got : [];
      this.listState = {loading: false, error: ''};
    } catch (e) {
      if (want === this.ds) this.listState = {loading: false, error: `Could not load the ${DS[want]} photos: ${e.message}`};
    }
  }

  setDataset(ds) {
    this.ds = ds;
    this.loadList();
  }

  choose(p) {
    if (this.job) return;  // the status line already names the running job
    if (!this.list.includes(p)) return;  // a thumbnail of the set shown before a switch
    this.pick = {dataset: this.ds, stem: p.stem, hw: p.hw};
    const i = lastIndex(this.session.races, r => r.photo && r.photo.dataset === this.ds && r.photo.stem === p.stem);
    this.show(i >= 0 ? this.session.races[i] : null, this.mode !== 'live');
    if (this.mode === 'live') this.start({kind: 'prepare', dataset: this.ds, stem: p.stem});
  }

  async init() {
    let failed = '';
    this.note('race', 'Loading the recording', false, true);
    let mode = 'replay', session, evidence;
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
    this.mode = mode || 'replay';
    this.session = {...session, races: Array.isArray(session.races) ? session.races : []};
    this.evidence = evidence || {};
    this.note('race', '');
    const last = this.session.races[this.session.races.length - 1];
    if (last && last.photo) {
      this.ds = last.photo.dataset;
      this.pick = {dataset: this.ds, stem: last.photo.stem, hw: last.photo.hw};
    }
    this.show(last || null);
    this.kshown = this.session.kodak || null;
    this.kclock = Infinity;
    this.kfinale(true);
    if (failed) this.note('race', failed, true);
    await this.loadList();
  }
}

export const demo = new Demo();
