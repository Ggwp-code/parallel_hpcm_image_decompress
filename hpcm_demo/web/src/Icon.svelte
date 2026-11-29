<script>
  // One icon set, one meaning each: play starts a race, a run or a replay; check is bit-exact or a finished step;
  // cross is not bit-exact or failed; spinner is GPU work running now. 'none' keeps the alignment of a list.
  let {name, label = ''} = $props();
</script>

<svg class="i i-{name}" viewBox="0 0 16 16" width="16" height="16" role={label ? 'img' : undefined}
  aria-label={label || undefined} aria-hidden={label ? undefined : 'true'}>
  {#if name === 'play'}
    <path d="M5 3.5v9l7.5-4.5z" fill="currentColor"/>
  {:else if name === 'check'}
    <path d="M3 8.5l3.2 3.2L13 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
  {:else if name === 'cross'}
    <path d="M4.5 4.5l7 7m0-7l-7 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
  {:else if name === 'spinner'}
    <circle cx="8" cy="8" r="5.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-dasharray="24 11"/>
  {/if}
</svg>
