<script>
  import {Tween} from 'svelte/motion';
  import {cubicOut} from 'svelte/easing';
  import Icon from './Icon.svelte';
  import Track from './Track.svelte';
  import {demo, REDUCED} from './demo.svelte.js';
  import {mark, ms, num, pct, refTip} from './lib.js';

  let {id, label, r, scale, lead} = $props();

  const ok = $derived(!!r && !r.error && num(r.ms));
  const running = $derived(demo.running === id);
  const live = $derived(!!demo.job && demo.job.kind === 'race');
  // A live result grows its bar and counts its time up when it arrives (feedback); a replay follows the shared clock.
  const grow = new Tween(0, {duration: 300, easing: cubicOut});
  $effect(() => { grow.set(ok ? r.ms : 0, {duration: live && !REDUCED.matches ? 300 : 0}); });
  const v = $derived(ok ? (live ? grow.current : Math.min(demo.clock, r.ms)) : 0);
  const done = $derived(ok && v >= r.ms);
  const icon = $derived(running ? ['spinner', 'measuring now'] : ok && !done ? null : mark(r));  // a result's mark lands when its bar ends
  const tip = $derived(refTip(r, demo.shown && demo.shown.photo.dataset));
  const ticked = $derived(demo.ticks.has(id));
</script>

<li class="rung" class:off={!ticked && !r} class:sel={demo.sel === id} class:lead={ok && lead && done} class:going={ok && !done}>
  <input type="checkbox" aria-label="Race {label}" checked={ticked} disabled={demo.ticksLocked()}
    onchange={e => demo.toggle(id, e.currentTarget.checked)}>
  <button type="button" class="name" title="Show this decode in the photo panel" aria-pressed={demo.sel === id}
    onclick={() => demo.select(id)}>{label}</button>
  <span class="ms" class:wait={running}>{ok ? ms(v) : running ? 'measuring' : r && r.error ? 'failed' : ''}</span>
  <span class="mark">{#if icon}<Icon name={icon[0]} label={icon[1]}/>{/if}</span>
  <div class="row-track">
    <Track width={ok ? pct(v, scale) : '0'} lead={ok && lead && done} {tip} at={tip ? pct(r.reference.median_ms, scale) : ''}
      err={r && r.error ? r.error : ''}/>
  </div>
</li>

<style>
  .rung { display: grid; grid-template-columns: 18px minmax(0, 1fr) auto 16px; align-items: center; column-gap: var(--s2); row-gap: var(--s1);
    padding: var(--row-pad) var(--s2); border-radius: var(--r3); font: var(--row); transition: background-color .15s; }
  .rung.sel { background: var(--accent-soft); }
  input { margin: 0; width: 16px; height: 16px; accent-color: var(--accent); }
  .name { border: 0; background: none; padding: 0; text-align: left; cursor: pointer; font: inherit; color: inherit; }
  .name:hover { text-decoration: underline; text-decoration-color: var(--line); text-underline-offset: 3px; }
  .sel .name { font-weight: 600; }
  .off .name, .off .ms { color: var(--muted); }
  .ms { text-align: right; min-width: 4.5em; font-weight: 600; letter-spacing: -0.01em; }
  .going .ms { color: var(--muted); }
  .ms.wait { font: var(--t2); color: var(--muted); }
  .lead .ms { color: var(--accent); }
  .mark { width: 16px; height: 16px; }
  .row-track { grid-column: 2 / 4; }
</style>
