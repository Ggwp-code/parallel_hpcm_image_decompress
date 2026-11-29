<script>
  import Icon from './Icon.svelte';
  import Status from './Status.svelte';
  import Track from './Track.svelte';
  import {demo} from './demo.svelte.js';
  import {WORKERS, fastest, kodakTip, num, pct, power, secs, times} from './lib.js';

  const k = $derived(demo.kshown);
  const runs = $derived(Object.fromEntries(((k && k.runs) || []).map(r => [r.workers, r])));
  const serial = $derived(runs[1]);
  const scale = $derived(Math.max(1, ...Object.values(runs).map(r => r.wall_ms).filter(num)) * 1.04);
  const lead = $derived(fastest(Object.values(runs).filter(r => num(r.wall_ms)).map(r => ({id: r.workers, ms: r.wall_ms}))));
  const t = $derived(demo.kclock);
  const run = $derived(runs[demo.kSel]);
  const photos = $derived((run && run.photos) || []);
  const saved = $derived(!(k && k.partial));  // a running job has saved no thumbnails yet
  const live = $derived(demo.mode === 'live');
  const pw = $derived(power((k && k.meta) || demo.session.meta));

  function row(w) {
    const r = runs[w], n = r && Array.isArray(r.photos) ? r.photos.length : 0, ok = !!r && num(r.wall_ms);
    const ref = w > 1 && k && k.reference && k.reference[w];
    const tick = ref && num(ref.median) && ref.median > 0 && serial && num(serial.wall_ms);
    const v = ok ? Math.min(t, r.wall_ms) : 0, done = ok && t >= r.wall_ms;
    return {  // a run's mark and speedup land when its bar ends on the replay clock
      r, ok, v, done,
      icon: w === demo.krunning ? ['spinner', 'measuring now'] : !r || !num(r.identical) || (ok && !done) ? null
        : r.identical === n ? ['check', `${n} of ${n} identical to the serial decode`] : ['cross', `${r.identical} of ${n} identical to the serial decode`],
      tip: tick ? kodakTip(ref, demo.evidence) : '', at: tick ? pct(serial.wall_ms / ref.median, scale) : '',
      x: w > 1 && done && serial && num(serial.wall_ms) ? times(serial.wall_ms / r.wall_ms) : '',
    };
  }
</script>

<section class="sec" aria-labelledby="kodak-h">
  <header>
    <h2 id="kodak-h">Many photos at once: the 24 Kodak photos on 1 to 4 workers</h2>
    <p class="muted">Throughput, not one photo's time: every worker decodes whole photos on the same GPU, and every result is compared with the serial decode.</p>
    {#if pw.capped}<p class="err">{pw.capped}</p>{/if}
    {#if pw.line}<p class="muted">{pw.line}</p>{/if}
  </header>
  <div class="kbody">
    <div class="kside">
      <ol class="rows">
        {#each WORKERS as w (w)}
          {@const x = row(w)}
          {@const isLead = x.ok && !!lead && lead.id === w && x.done}
          <li class="krun" class:sel={w === demo.kSel} class:off={!x.r && w !== demo.krunning} class:lead={isLead} class:going={x.ok && !x.done}>
            <button type="button" class="name" aria-pressed={w === demo.kSel} onclick={() => { demo.kSel = w; }}>
              {w === 1 ? '1 worker, one photo at a time' : w + ' workers'}</button>
            <span class="ms">{x.ok ? secs(x.v) : w === demo.krunning ? 'measuring' : ''}</span>
            <span class="x">{x.x}</span>
            <span class="mark">{#if x.icon}<Icon name={x.icon[0]} label={x.icon[1]}/>{/if}</span>
            <div class="row-track"><Track width={x.ok ? pct(x.v, scale) : '0'} lead={isLead} tip={x.tip} at={x.at}/></div>
          </li>
        {/each}
      </ol>
      <div class="go">
        {#if live}
          <button type="button" class="primary" disabled={!!demo.job} onclick={() => demo.kodak()}><Icon name="play"/>Run on the 24 Kodak photos</button>
        {/if}
        <button type="button" class={live ? 'quiet' : 'primary'} disabled={!!demo.job || !(k && !k.partial && k.runs && k.runs.length)}
          onclick={() => demo.replayKodak()}><Icon name="play"/>Replay</button>
      </div>
      <Status s={demo.status.kodak}/>
      {#if demo.ksaid}<p class="ksaid">{demo.ksaid}</p>{/if}
    </div>
    <div class="kgrid" aria-label="Kodak photos of the selected run">
      {#each photos.length ? photos : Array.from({length: 24}, () => ({})) as p}
        {@const on = num(p.end_ms) && p.end_ms <= t}
        <div class="cell" class:on class:busy={!on && num(p.start_ms) && p.start_ms <= t}>
          {#if saved && p.thumb}<img alt="Kodak {p.id}" src={demo.url(p.thumb)}>{/if}
        </div>
      {/each}
    </div>
  </div>
</section>

<style>
  .kbody { display: grid; grid-template-columns: minmax(340px, 460px) minmax(0, 1fr); gap: var(--s6); align-items: start; }
  .kside { display: flex; flex-direction: column; gap: var(--s3); min-width: 0; }
  .rows { list-style: none; padding: 0; margin: 0 calc(-1 * var(--s2)); display: flex; flex-direction: column; }
  .krun { display: grid; grid-template-columns: minmax(0, 1fr) auto auto 16px; align-items: center; column-gap: var(--s2); row-gap: 6px;
    padding: 6px var(--s2); border-radius: var(--r3); transition: background-color .15s; }
  .krun.sel { background: var(--accent-soft); }
  .name { border: 0; background: none; padding: 0; text-align: left; cursor: pointer; font: inherit; color: inherit; }
  .sel .name { font-weight: 600; }
  .off .name { color: var(--muted); }
  .ms { text-align: right; min-width: 4em; font-weight: 600; }
  .going .ms { color: var(--muted); }
  .lead .ms { color: var(--accent); }
  .x { min-width: 3.5em; text-align: right; color: var(--muted); }
  .mark { width: 16px; height: 16px; }
  .row-track { grid-column: 1 / 4; }
  .go { display: flex; align-items: center; flex-wrap: wrap; gap: var(--s2); }
  .ksaid { max-width: 60ch; }
  .kgrid { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 6px; max-width: 960px; }
  .cell { position: relative; aspect-ratio: 3 / 2; background: var(--surface); border-radius: var(--r2); overflow: hidden; }
  .cell img { width: 100%; height: 100%; object-fit: contain; display: block; opacity: 0; transition: opacity .15s; }
  .cell.on img { opacity: 1; }
  .cell.busy { background: var(--accent-tile); outline: 2px solid var(--accent); outline-offset: -2px; }
  @media (max-width: 900px) {
    .kbody { grid-template-columns: minmax(0, 1fr); }
    .kgrid { grid-template-columns: repeat(6, minmax(0, 1fr)); }
  }
</style>
