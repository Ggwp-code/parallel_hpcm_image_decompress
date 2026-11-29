<script>
  import Icon from './Icon.svelte';
  import {demo} from './demo.svelte.js';
  import {DS} from './lib.js';

  let box;
  const picked = p => !!demo.pick && demo.pick.dataset === demo.ds && demo.pick.stem === p.stem;
  $effect(() => {  // keep the picked photo in view inside the scrolling grid
    demo.list; demo.pick;
    const on = box && box.querySelector('[aria-pressed="true"]');
    if (on) box.scrollTop = on.offsetTop - 2;
  });
</script>

<div class="picker">
  <div class="switch" role="group" aria-label="Photo set">
    {#each Object.entries(DS) as [key, name]}
      <button type="button" aria-pressed={demo.ds === key} onclick={() => demo.setDataset(key)}>{name}</button>
    {/each}
  </div>
  <div class="thumbs" aria-label="Photos" aria-busy={!!demo.job} bind:this={box}>
    {#if demo.listState.loading}
      <p class="muted"><Icon name="spinner"/><span>Loading the {DS[demo.ds]} photos</span></p>
    {:else if demo.listState.error}
      <p class="err"><Icon name="cross"/><span>{demo.listState.error}</span></p>
    {:else if !demo.list.length}
      <p class="muted">{demo.mode === 'live' ? `No ${DS[demo.ds]} photos found.` : `This session has no race on a ${DS[demo.ds]} photo.`}</p>
    {:else}
      {#each demo.list as p (p.stem)}
        <button type="button" class="th" aria-pressed={picked(p)} title="{p.stem}{p.hw ? `, ${p.hw[1]} x ${p.hw[0]} px` : ''}"
          onclick={() => demo.choose(p)}>{#if p.thumb}<img src={p.thumb} alt={p.stem} loading="lazy">{:else}{p.stem}{/if}</button>
      {/each}
    {/if}
  </div>
  {#if demo.session.meta && demo.session.meta.note}<p class="note">{demo.session.meta.note}</p>{/if}
</div>

<style>
  .picker { display: flex; gap: var(--s3); align-items: flex-start; }
  .thumbs { position: relative; flex: 1; min-width: 0; max-height: var(--thumbs-h); overflow-y: auto; display: grid;
    grid-template-columns: repeat(auto-fill, minmax(var(--thumb-w), 1fr)); grid-auto-rows: var(--thumb-h); gap: var(--s2);
    align-content: start; padding: 3px; }
  .thumbs > p { display: flex; gap: var(--s2); align-items: center; font: var(--t2); grid-column: 1 / -1; }
  .th { padding: 0; border: 0; border-radius: var(--r2); background: var(--surface); overflow: hidden; cursor: pointer;
    font: var(--t1); color: var(--muted); }
  .th img { display: block; width: 100%; height: 100%; object-fit: cover; }
  .th[aria-pressed="true"] { outline: 2px solid var(--accent); outline-offset: 1px; }
  .note { flex: none; white-space: nowrap; font: 600 var(--t2); padding: var(--s1) var(--s2); background: var(--surface); border-radius: var(--r2); }
  @media (max-width: 600px) {
    .picker { flex-direction: column; align-items: stretch; }
  }
</style>
