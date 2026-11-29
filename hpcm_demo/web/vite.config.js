import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

// Builds exactly hpcm_demo/page/app.js (one classic IIFE script) and hpcm_demo/page/style.css. The hand-written
// page/index.html keeps the two tags that hpcm_demo/recording.py export_html replaces, so it is never touched here.
export default defineConfig({
  plugins: [svelte(), {
    name: 'inline-safe',  // export_html inlines both files into <script> and <style> elements
    enforce: 'post',
    generateBundle(_, bundle) {
      const names = Object.keys(bundle).sort().join(', ');
      if (names !== 'app.js, style.css') this.error(`expected app.js and style.css, got ${names}`);
      for (const f of Object.values(bundle)) {
        const text = f.type === 'chunk' ? f.code : String(f.source);
        if (/<\/(script|style)/i.test(text)) this.error(`${f.fileName} contains a closing script or style tag`);
        if (f.type === 'chunk' && (f.imports.length || f.dynamicImports.length)) this.error('app.js must not load other chunks');
      }
    },
  }],
  publicDir: false,
  build: {
    outDir: '../page',
    emptyOutDir: false,
    target: 'es2022',  // no lowered class-field helpers outside the IIFE
    lib: { entry: 'src/main.js', formats: ['iife'], name: 'hpcmLadder', fileName: () => 'app.js', cssFileName: 'style' },
  },
});
