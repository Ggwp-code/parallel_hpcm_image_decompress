<script>
  import Icon from './Icon.svelte';
  let {s} = $props();  // {text, err, spin} or null
</script>

<p class="status" class:err={s && s.err} role="status">
  {#if s}
    {#if s.spin}<Icon name="spinner"/>{:else if s.err}<Icon name="cross"/>{/if}<span>{s.text}</span>
  {/if}
</p>

<style>
  .status { display: flex; align-items: flex-start; gap: var(--s2); font: var(--t2); color: var(--muted); }
  .status :global(.i) { margin-top: 2px; }
  .status.err { color: var(--error); }
</style>
