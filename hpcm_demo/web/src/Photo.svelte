<script>
  import {fade, slide} from 'svelte/transition';
  import Icon from './Icon.svelte';
  import {demo, REDUCED} from './demo.svelte.js';
  import {DS, LABEL, NA, cost, ms, num, pct, power, results, verdict} from './lib.js';

  const d = n => ({duration: REDUCED.matches ? 0 : n});
  const s = $derived(demo.shown);
  const p = $derived((s && s.photo) || demo.pick);
  const r = $derived(s ? results(s)[demo.sel] : undefined);
  const hw = $derived(p && p.hw);
  const job = $derived(demo.job);
  const steps = $derived(job && job.body && job.kind !== 'kodak');
  const seam = $derived(demo.seamK >= 0 && r && r.file === 't512' && s.seams && s.seams[demo.seamK]);
  // the verdict shows under a decoded photo, or under the message of a race that stopped early
  const said = $derived(!steps && p && r && !r.error && (s.partial || (r.img && hw)) ? verdict(r, s) : null);
  const costLine = $derived(r && !steps && p && !(s && s.partial) && r.img && hw ? cost(r, s, demo.evidence) : '');
  const zoomable = $derived(!!costLine && r.file === 't512' && s.seams && s.seams.length);
  const pw = $derived(power((s && s.meta) || demo.session.meta));
  const t = $derived(demo.clock);

  // the prepare and race steps; rung steps are shown on the ladder itself
  const rungLabels = new Set(Object.values(LABEL));
  const stepList = $derived(steps ? job.steps.filter(x => !rungLabels.has(x.label)) : []);

  function crop(x) {
    const [, W] = hw, size = num(x.size) ? x.size : 96;
    const left = Math.min(Math.max(x.x - size / 2, 0), Math.max(W - size, 0));
    return pct(x.x - left, size);
  }
</script>

<figure class="photo">
  <figcaption class="cap">
    {#if p}
      <span><b>{p.stem}</b>, {DS[p.dataset] || p.dataset}{hw ? `, ${hw[1]} x ${hw[0]} px` : ''}</span>
      {#if r && !(job && job.body && job.kind !== 'kodak')}<span>Showing: {LABEL[r.id] || r.id}</span>{/if}
    {/if}
  </figcaption>
  {#if pw.capped}<p class="err">{pw.capped}</p>{/if}
  <div class="frame">
    {#if steps}
      <div class="steps"><div>
        <h3>{job.kind === 'prepare' ? `Preparing ${demo.pick.stem}` : `Racing ${job.body.rungs ? job.body.rungs.length : ''} rungs on ${demo.pick.stem}`}</h3>
        <ol>
          {#each stepList as x (x.label)}
            <li class={x.state} in:slide={d(150)}>
              <Icon name={x.state === 'done' ? 'check' : x.state === 'running' ? 'spinner' : 'none'}/>
              <span>{x.label}</span><span class="t">{x.state === 'done' && num(x.ms) && x.ms > 0 ? ms(x.ms) : ''}</span>
            </li>
          {:else}
            {#if job.kind === 'prepare'}<li class="running"><Icon name="spinner"/><span>Starting</span></li>{/if}
          {/each}
          {#if job.kind === 'race'}
            <li class="pending"><Icon name="none"/><span>Each rung runs alone on the GPU after one untimed warm-up. The photos appear when the race is saved.</span></li>
          {/if}
        </ol>
      </div></div>
    {:else if !p}
      <p class="empty">{demo.mode === 'live' ? 'Pick a photo above. It is encoded once, whole and as 512 px and 256 px tiles; then race the ticked rungs on it.' : 'This session has no race.'}</p>
    {:else if r && r.error}
      <p class="empty err">{LABEL[r.id] || r.id} failed: {r.error}</p>
    {:else if s && s.partial}
      <p class="empty">The decoded photos of this race were not saved because it stopped early. The times on the ladder were measured.</p>
    {:else if !r}
      <p class="empty">{demo.mode === 'live' ? "Tick rungs and press Race. Each rung's decoded photo appears here when its decode ends." : 'This rung was not in the recorded race.'}</p>
    {:else if !r.img || !hw}
      <p class="empty">Decoded photo {NA}.</p>
    {:else if seam}
      <!-- The zoom replaces the photo in the frame: at 1280x720 there is no room for both. -->
      <div class="seamview">
        {#each [['Whole file', seam.whole], ['512 px tiles', seam.tiled]] as [cap, img]}
          <figure>
            <figcaption>{cap}</figcaption>
            <div class="crop">
              <img alt="{cap}: crop across the tile boundary" src={demo.url(img)}>
              <i class="mk up" style:left={crop(seam)}></i><i class="mk dn" style:left={crop(seam)}></i>
            </div>
          </figure>
        {/each}
        <div class="about">
          <span class="muted">{num(seam.size) ? seam.size : NA} px crops across the tile boundary (marked), enlarged without smoothing.</span>
          {#if s.seams.length > 1}
            {#each s.seams as x, i}
              <button type="button" class="quiet small" aria-pressed={i === demo.seamK} onclick={() => { demo.seamK = i; }}>x = {x.x}</button>
            {/each}
          {/if}
        </div>
      </div>
    {:else}
      {@const [H, W] = hw}
      {@const tiles = r.tiles || []}
      <div class="pic" style:--ar={W / H}>
        <img alt="{LABEL[r.id]}: decoded photo" src={demo.url(r.img)} class:on={num(r.ms) && (tiles.length ? true : t >= r.ms)}>
        {#each tiles as tile}
          {@const on = num(r.ms) && tile.end_ms <= t}
          {@const busy = num(r.ms) && !on && tile.start_ms <= t}
          <div class="cover" class:on class:busy style:left={pct(tile.left, W)} style:top={pct(tile.top, H)}
            style:width={pct(tile.w, W)} style:height={pct(tile.h, H)}>{busy && num(tile.worker) ? `worker ${tile.worker + 1}` : ''}</div>
        {/each}
      </div>
    {/if}
  </div>
  <div class="notes">
    {#if said}<p class="verdict">{#if said.icon}<Icon name={said.icon}/>{/if}<span>{said.text}</span></p>{/if}
    {#if costLine}
      <p class="cost">{costLine}
        {#if zoomable}
          <button type="button" class="quiet small" aria-pressed={demo.seamK >= 0}
            onclick={() => { demo.seamK = demo.seamK >= 0 ? -1 : 0; }}>{demo.seamK >= 0 ? 'Back to the photo' : 'Zoom on a tile boundary'}</button>
        {/if}
      </p>
    {/if}
    {#if demo.win}<p class="said" in:fade={d(200)}>{demo.win.said}</p>{/if}
    {#if pw.line}<p class="said">{pw.line}</p>{/if}
  </div>
</figure>

<style>
  .photo { display: flex; flex-direction: column; gap: var(--s2); min-width: 0; min-height: 0; margin: 0; }
  .cap { display: flex; flex-wrap: wrap; justify-content: space-between; column-gap: var(--s3); font: var(--t2); color: var(--muted); }
  .cap b { color: var(--text); font-weight: 600; }
  .frame { flex: 1 1 0; min-height: 0; container-type: size; display: grid; place-items: center; }
  .frame > .empty, .frame > .steps { place-self: stretch; display: grid; place-content: center; padding: var(--s4);
    background: var(--surface); border-radius: var(--r3); }
  .pic { position: relative; aspect-ratio: var(--ar); width: min(100cqw, calc(100cqh * var(--ar))); background: var(--surface);
    border-radius: var(--r3); overflow: hidden; }
  .pic img { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; transition: opacity .15s; }
  .pic img.on { opacity: 1; }
  .cover { position: absolute; display: grid; place-items: center; background: var(--surface); outline: 1px solid var(--page);
    font: 600 var(--t2); color: var(--muted); transition: background-color .15s, color .15s; }
  .cover.busy { background: var(--accent-tile); outline: 2px solid var(--accent); outline-offset: -2px; color: var(--accent); }
  .cover.on { background: transparent; color: transparent; outline: 1px solid rgb(255 255 255 / .45); }
  .empty { text-align: center; color: var(--muted); text-wrap: balance; }
  .empty.err { color: var(--error); }
  .steps { font: var(--t2); }
  .steps > div { display: flex; flex-direction: column; gap: var(--s3); width: min(460px, 100%); }
  .steps h3 { margin: 0; font: 600 var(--t4); }
  .steps ol { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: var(--s2); }
  .steps li { display: flex; align-items: flex-start; gap: var(--s2); }
  .steps li :global(.i) { margin-top: 2px; }
  .steps li.running { font-weight: 600; }
  .steps li.running :global(.i), .steps li.done :global(.i) { color: var(--accent); }
  .steps li.pending { color: var(--muted); }
  .steps .t { margin-left: auto; padding-left: var(--s3); }
  .notes { display: flex; flex-direction: column; gap: var(--s1); }
  .verdict { display: flex; align-items: flex-start; gap: var(--s2); font: var(--note); }
  .verdict :global(.i) { margin-top: calc((1lh - 16px) / 2); }
  .cost { font: var(--note); color: var(--muted); }
  .cost .quiet { margin-left: var(--s2); }
  .said { font: var(--note); color: var(--muted); }
  .seamview { display: flex; flex-wrap: wrap; justify-content: center; align-content: center; gap: var(--s2) var(--s5); font: var(--t2); }
  .seamview figure { display: flex; flex-direction: column; gap: var(--s2); margin: 0; }
  .crop { position: relative; width: min(38cqw, calc(100cqh - 112px)); aspect-ratio: 1; margin-block: var(--s2); }
  .crop img { display: block; width: 100%; height: 100%; image-rendering: pixelated; border-radius: var(--r2); }
  .mk { position: absolute; width: 2px; height: 6px; margin-left: -1px; background: var(--text); }
  .mk.up { top: -8px; }
  .mk.dn { bottom: -8px; }
  .about { flex-basis: 100%; display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: var(--s2); }
</style>
