<script>
  // A bar on a zero-based shared scale, an optional campaign reference tick, and a one-line error in place of the bar.
  let {width = '0', lead = false, tip = '', at = '', err = ''} = $props();
</script>

<div class="track" class:fail={!!err}>
  {#if err}
    <span class="err" title={err}>{err}</span>
  {:else}
    <i class="bar" class:lead style:width={width}></i>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (focus shows the tick's tooltip to keyboard users) -->
    {#if tip}<i class="ref" tabindex="0" role="img" aria-label={tip} data-tip={tip} style:left={at}></i>{/if}
  {/if}
</div>

<style>
  .track { position: relative; height: var(--bar-h); background: var(--surface); border-radius: var(--bar-h); }
  .bar { position: absolute; inset: 0 auto 0 0; background: var(--bar); border-radius: var(--bar-h); }
  .bar.lead { background: var(--accent); }
  .track.fail { height: auto; background: none; font: var(--t2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--error); }
  .ref { position: absolute; top: -4px; bottom: -4px; width: 2px; margin-left: -1px; background: var(--text); border-radius: 1px; cursor: help; }
  .ref::before { content: ""; position: absolute; inset: 0 -6px; }
  .ref:hover::after, .ref:focus::after { content: attr(data-tip); position: absolute; bottom: calc(100% + 6px); right: -8px; z-index: 2;
    white-space: nowrap; font: var(--t1); background: var(--text); color: var(--page); padding: 4px 8px; border-radius: var(--r2); }
</style>
