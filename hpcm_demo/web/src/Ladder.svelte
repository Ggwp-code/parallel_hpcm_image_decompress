<script>
  import {fade} from 'svelte/transition';
  import Icon from './Icon.svelte';
  import Rung from './Rung.svelte';
  import Status from './Status.svelte';
  import {demo, REDUCED} from './demo.svelte.js';
  import {GROUPS, IDS, LABEL, fastest, num, results, timed} from './lib.js';

  const res = $derived(results(demo.shown));
  const lead = $derived(fastest(timed(demo.shown)));
  const scale = $derived(Math.max(1, ...Object.values(res).flatMap(r => [r.ms, r.reference && r.reference.max_ms]).filter(num)) * 1.04);
  const live = $derived(demo.mode === 'live');
  const s = $derived(demo.shown);
  const canReplay = $derived(!demo.job && !!s && !s.partial && timed(s).some(r => r.img));
  const RATES = [[1, '1x', 'real time'], [0.25, '0.25x', '4x slower than real time'], [0.1, '0.1x', '10x slower than real time']];
</script>

<div class="ladder">
  <header>
    <h2>Decoder ladder</h2>
    <p class="muted">Each rung marked + adds one change to the rung above; the last two are alternatives.</p>
  </header>
  <div class="groups">
    {#each GROUPS as group}
      <ol class="rows">
        {#each group as id (id)}
          <Rung {id} label={LABEL[id]} r={res[id]} {scale} lead={!!lead && lead.id === id}/>
        {/each}
      </ol>
    {/each}
  </div>
  <div class="go">
    {#if live}
      <button type="button" class="primary" disabled={!!demo.job || !demo.pick || !IDS.some(id => demo.ticks.has(id))}
        onclick={() => demo.race()}><Icon name="play"/>Race the ticked rungs</button>
    {/if}
    <button type="button" class={live ? 'quiet' : 'primary'} disabled={!canReplay} title="Replay (R)" aria-keyshortcuts="r"
      onclick={() => demo.replayRace()}><Icon name="play"/>Replay</button>
    <div class="switch" role="group" aria-label="Replay speed">
      {#each RATES as [rate, text, title]}
        <button type="button" aria-pressed={demo.rate === rate} {title} onclick={() => { demo.rate = rate; }}>{text}</button>
      {/each}
    </div>
  </div>
  <div class="finale">
    <Status s={demo.status.race}/>
    {#if demo.win}
      <p class="winner" in:fade={{duration: REDUCED.matches ? 0 : 200}}>
        {#each demo.win.lines as [head, name, tail]}<span>{head}<b>{name}</b>{tail}</span>{/each}
      </p>
    {/if}
  </div>
</div>

<style>
  .ladder { display: flex; flex-direction: column; gap: var(--s2); min-height: 0; }
  header { display: flex; flex-direction: column; gap: 2px; }
  header p { font: var(--t2); }
  .groups { display: flex; flex-direction: column; gap: calc(2 * var(--row-pad)); margin-inline: calc(-1 * var(--s2)); }
  .rows { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; }
  .go { display: flex; align-items: center; flex-wrap: wrap; gap: var(--s2); --btn-font: var(--row); }
  .finale { display: flex; flex-direction: column; gap: var(--s1); }
  .winner { display: flex; flex-direction: column; gap: 2px; font: var(--win); }
  .winner b { font-weight: 600; }
</style>
