<script>
  import Ladder from './Ladder.svelte';
  import Photo from './Photo.svelte';
  import Picker from './Picker.svelte';
  import Why from './Why.svelte';
  import Kodak from './Kodak.svelte';
  import {demo} from './demo.svelte.js';
  import {provenance} from './lib.js';

  demo.init();

  function key(e) {  // R replays the race: one key for the presenter
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || (e.key !== 'r' && e.key !== 'R')) return;
    e.preventDefault();
    demo.replayRace();
  }
</script>

<svelte:window onkeydown={key}/>

<main>
  <section class="race" aria-labelledby="headline">
    <h1 id="headline">How one HPCM photo is decoded, and what each decoder change does to its time and pixels</h1>
    <Picker/>
    <div class="stage">
      <Ladder/>
      <Photo/>
    </div>
  </section>
  <Why/>
  <Kodak/>
</main>
<footer>{provenance(demo.mode, demo.session.meta)}</footer>

<style>
  /* section 1: picker, ladder and photo fill the first screen */
  .race { height: 100vh; height: 100dvh; min-height: 600px; display: flex; flex-direction: column; gap: 12px; padding-block: var(--s3); }
  .stage { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(360px, var(--ladder-w)) minmax(0, 1fr); gap: var(--s5); }
  footer { margin-top: var(--s7); padding-block: var(--s4) var(--s5); font: var(--t2); color: var(--muted); }
  @media (max-width: 900px) {
    .race { height: auto; min-height: 0; }
    .stage { grid-template-columns: minmax(0, 1fr); }
    .stage :global(.frame) { flex: none; height: 62vw; }
  }
</style>
