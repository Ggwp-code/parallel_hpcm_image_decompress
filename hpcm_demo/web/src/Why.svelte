<script>
  import {demo} from './demo.svelte.js';
  import {ANATOMY, NA, PHASES, axis, ms, num, pct, reasons, results} from './lib.js';

  const NAMES = Object.fromEntries(PHASES);
  const race = $derived(demo.why.race);
  const a = $derived((race && race.anatomy) || {});
  const whole = $derived(Array.isArray(a.whole) ? a.whole : null);
  const tiles = $derived(Array.isArray(a['tiles512-4']) ? a['tiles512-4'] : null);
  const T = $derived(Math.max(1, ...[...(whole || []), ...(tiles || [])].map(x => x[4]).filter(num)));
  const lanes = $derived(tiles ? Math.max(...tiles.map(x => x[2]).filter(num)) + 1 : 0);
  const sub = $derived(!race ? '' : race.partial ? 'This race stopped early: no instrumented pass ran, and the sentences use the rungs it measured.'
    : `Timelines: one ${(race.anatomy && race.anatomy.label) || ANATOMY}. The sentences use the timed results above.`);
  const wholeCap = $derived.by(() => {
    if (!whole) return '';
    const end = Math.max(...whole.map(x => x[4])), cpu = whole.filter(x => x[0] === 'rans').reduce((s, x) => s + x[4] - x[3], 0);
    return `CPU entropy decoding takes ${ms(cpu)} of the ${ms(end)} pass; the GPU phases take the rest.`;
  });
</script>

{#snippet timeline(title, caption, rows, names)}
  <figure class="tl">
    <figcaption><b>{title}.</b> {caption}</figcaption>
    <div class="lanes">
      {#each names as name, k}
        <span>{name}</span>
        <div class="lane">
          {#each rows.filter(x => x[2] === k) as [ph, , , s, e]}
            <i class="ph ph-{ph}" style:left={pct(s, T)} style:width={pct(Math.max(e - s, 0), T)} title="{NAMES[ph] || ph}: {ms(e - s)}"></i>
          {/each}
        </div>
      {/each}
      <span></span>
      <div class="axis">{#each axis(T) as v}<span style:left={pct(v, T)}>{v} ms</span>{/each}</div>
    </div>
  </figure>
{/snippet}

<section class="sec" aria-labelledby="why-h">
  <header>
    <h2 id="why-h">Why each rung is faster, or not</h2>
    <p class="muted">{sub}</p>
  </header>
  {#if !race}
    <p class="muted">{demo.why.pending ? 'The phase timelines and one reason per rung appear when this race is saved.'
      : demo.mode === 'live' ? 'Race a photo above; its phase timelines and one reason per rung appear here.' : 'This session has no race.'}</p>
  {:else}
    <div class="why">
      <div class="tls">
        {#if race.partial}
          <p class="muted">Phase timelines: {NA}.</p>
        {:else}
          <p class="legend">{#each PHASES as [k, name]}<span><i class="ph-{k}"></i>{name}</span>{/each}</p>
          {#if whole}
            {@render timeline('Whole photo, the + CPU/GPU overlap decoder', wholeCap, whole, ['decoder'])}
          {:else}
            <p class="muted">Whole-photo timeline: {NA}{a.whole_error ? ` (${a.whole_error})` : ''}.</p>
          {/if}
        {/if}
        {#if tiles}
          {@render timeline('512 px tiles, 4 workers', `${new Set(tiles.map(x => x[1])).size} tiles on ${lanes} workers sharing one GPU; the worker lanes run at the same time.`,
            tiles, Array.from({length: lanes}, (_, k) => `worker ${k + 1}`))}
        {:else if !race.partial && results(race)['tiles512-4']}
          <p class="muted">Tile timeline: {NA}{a['tiles512-4_error'] ? ` (${a['tiles512-4_error']})` : ''}.</p>
        {/if}
      </div>
      <ul class="reasons">
        {#each reasons(race) as x (x.id)}
          <li><b>{x.label}.</b> <span class:err={x.err}>{x.text}</span></li>
        {/each}
      </ul>
    </div>
  {/if}
</section>

<style>
  .why { display: grid; grid-template-columns: minmax(0, 3fr) minmax(300px, 2fr); gap: var(--s6); align-items: start; }
  .tls { display: flex; flex-direction: column; gap: var(--s5); min-width: 0; }
  .legend { display: flex; flex-wrap: wrap; gap: var(--s2) var(--s4); font: var(--t2); }
  .legend span { display: inline-flex; align-items: center; gap: var(--s2); }
  .legend i { width: 12px; height: 12px; border-radius: var(--r1); }
  .tl { display: flex; flex-direction: column; gap: var(--s3); margin: 0; }
  .tl figcaption { font: var(--t2); color: var(--muted); max-width: 72ch; text-wrap: pretty; }
  .tl figcaption b { color: var(--text); font-weight: 600; }
  .lanes { display: grid; grid-template-columns: 72px minmax(0, 1fr); column-gap: var(--s3); row-gap: 6px; align-items: center;
    font: var(--t2); color: var(--muted); }
  .lane { position: relative; height: 22px; background: var(--surface); border-radius: var(--r1); overflow: hidden; }
  .ph { position: absolute; top: 0; bottom: 0; min-width: 1px; }
  .ph-hyper { background: var(--ph-hyper); }
  .ph-prior { background: var(--ph-prior); }
  .ph-rans { background: var(--ph-rans); }
  .ph-synthesis { background: var(--ph-synthesis); }
  .axis { position: relative; height: 16px; font: var(--t1); color: var(--muted); }
  .axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
  .axis span:first-child { transform: none; }
  .reasons { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: var(--s4); max-width: 64ch; }
  .reasons b { display: block; font-weight: 600; margin-bottom: 2px; }
  @media (max-width: 900px) {
    .why { grid-template-columns: minmax(0, 1fr); }
  }
</style>
