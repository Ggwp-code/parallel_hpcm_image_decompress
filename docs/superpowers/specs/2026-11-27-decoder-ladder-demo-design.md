# Decoder ladder demo: design

Status: approved by the user 2026-11-27. This supersedes the three-act page in `2026-11-27-live-parallel-demo-design.md`. Its server, recording store, GPU lock and measurement code (commits 6af523f..e354f3d) are reused; the page is replaced.

## Why

The user reviewed the three-act preview and rejected it:
- "the site isn't really good";
- "it make[s] it seem like we are just using 4 threads and that's all the project";
- "there should not be like 3 tabs";
- they want "a live env where i can run like an image through a clic run or tecnick run to see in real time what's faster";
- "it doesn't say anything ... about the previous work done on the hpcm algo".

From three mockups they chose **C: build the decoder up, live.** The earlier HPCM work becomes a ladder of decoders you tick, and each tick adds a racer on the photo you picked.

Their design rules, verbatim in intent:
- no filler badges, no redundant tables, no random words;
- no monospace without a reason;
- use a design system;
- show the actual product first and enlarge it;
- group with spacing;
- a specific headline;
- one accent colour;
- consistent icons;
- no embellishments;
- headlines that wrap properly;
- align by eye;
- tabular numbers;
- loading states;
- useful animated feedback;
- real design references;
- "don't make it look like something I am selling, just how the algorithm works".

## What the page is

One page, top to bottom, no tabs.

**1. The ladder and the race, together; the largest thing on the page.**

```
 How one HPCM photo is decoded, and each step that made it faster without changing a pixel
 ------------------------------------------------------------------------------------------
 Photo  [CLIC v] [ thumb strip of the set ... ]            <photo name>, <W x H>, <file size>
 ------------------------------------------------------------------------------------------
 Decoder ladder (each rung adds one change)      |   the photo, decoding
 [x] Stock HPCM                       ____ ms #  |   +-------------------------------+
 [x] + native rANS entropy decoder    ____ ms #  |   |  whole-image rungs: appears    |
 [x] + CPU/GPU overlap                ____ ms #  |   |  when its decode ends          |
 [x] + 4 tiles decoded in parallel    ____ ms #  |   |  tile rungs: tiles appear as   |
 [ ] + 4 workers, 256 px tiles          ...      |   |  each worker finishes          |
 [ ] FP16 synthesis (changes pixels)    ...      |   +-------------------------------+
     [ Race ]                                    |   bit-exact against stock: yes / no
 ------------------------------------------------------------------------------------------
```

- Each rung row is one racer. Its bar grows on a shared clock, in real time.
- The photo panel shows the rung you select, or the one currently playing.
- Each rung names exactly what it changes. No marketing words.

**2. Why each rung is faster or not**, directly under the race, built from the same run. One timeline per ticked rung, with phases (hyperprior, prior networks, CPU entropy decoding, synthesis), which shows:
- where the CPU entropy work hides behind GPU work (overlap);
- that the GPU work dominates;
- how tiles split it across workers.

One short sentence per rung, specific to the measured run, such as "overlap hides <x> ms of CPU decoding behind the attention step on this photo", with <x> from the run.

**3. Many photos at once (throughput).**
- A compact second ladder on the Kodak set: serial versus 2, 3 and 4 workers, run live on the 24 photos with a thumbnail grid filling.
- It is the multi-image part of the project, so it stays, but smaller than section 1.

**4. What the repeated measurements say.**
- No separate table.
- The 3-process medians and ranges appear as a reference tick on each bar of sections 1 and 3 ("median of 3 runs on CLIC: <x> ms", from the aggregate).
- One line of text covers the tile cost: BD-rate and the visible seam, with a zoom on a real tile boundary.

## Goals, non-goals, anti-goals

**Goals**
- Pick any CLIC (41) or Tecnick (100) photo, tick rungs, race them live, and see which is faster, with its exactness.
- The project's earlier work is in the rungs and the sentences:
  - stock HPCM;
  - the native rANS decoder (3.9x on entropy alone, about 4.3% end to end);
  - CPU/GPU overlap (about 0.8% more);
  - FP16 synthesis (about 34% faster, not bit-exact);
  - then the parallel work: tiles, and many photos.
- Replay and offline export still work, as in the previous design.

**Non-goals**
- No change to `hpcm_parallel/`, `hpcm_codec/`, `hpcm_bench/` or `hpcm_research/`.
- No new Python dependencies.
- No internet; system fonts only.

**Anti-goals**
- Racing two decoders on the GPU at the same time.
- Any time not measured on this run, or not labelled as the repeated median.
- A rung claimed as exact that is not.
- A sales or landing-page look: no hero marketing copy, no feature-card grid, no badges.
- Three tabs.

## How a race runs (fair, real time)

1. **Picking a photo** encodes it once, as the whole-image file and the 512 and 256 tiled files, in a loading state that shows each step. This uses the existing `encode_file` and `encode_tiled` under the GPU lock.
2. **Race** runs the ticked rungs one after another on the GPU, never together, after one untimed warm-up per rung on the request thread. Each rung's result streams to the page as soon as it finishes, so the bars move during the measurement: Server-Sent Events, or polling, which is the builder's call. Tile rungs also stream per-tile completion.
3. **When all rungs are done,** the page replays them side by side on one shared clock at real speed, with a winner line. This is labelled "measured just now, one decoder at a time on this GPU, replayed side by side".
4. **Exactness:**
   - every exact rung is checked with `torch.equal` against stock HPCM's image of the same file;
   - tiled rungs are checked against the serial tiled decode of the same tiled file, since tiling is a different file;
   - FP16 is labelled with its measured PSNR change instead.

## Design system

`hpcm_demo/DESIGN.md` holds the tokens as CSS variables in `style.css`:
- **Neutrals:** a neutral scale.
- **Accent:** one accent for interactive and active state (the race button, the playing rung, the leader).
- **Data colours:** a separate, restrained four-colour palette for timeline phases, colour-blind safe.
- **Type:** the system sans stack, a 6-step type scale, and `font-variant-numeric: tabular-nums` on every number. No monospace except file names, if any.
- **Spacing:** an 8 px scale with grouped sections and generous gaps; no decorative borders, shadows or gradients.
- **Icons:** one small inline set used consistently (play, check, cross, spinner), or none.
- **States:** loading (encoding, warming up, measuring rung N of M), busy GPU, error and empty.
- **Motion:** only for feedback: bars growing, tiles appearing, the active rung. Reduced-motion respected.

The reference sources could not be used:
- UXKIN is not connected;
- Mobbin needs a paid plan;
- Awwwards returned HTTP 403.

So this direction is not based on real reference sites. If the user has specific design boards, they replace these defaults.

## Reuse and changes

- **Reused:** `hpcm_demo/recording.py` (format version bump for ladder runs), `hpcm_demo/server.py` (GPU lock, file serving, modes), and `scripts/demo_live.py`.
- **`hpcm_demo/measure.py`:** gains photo selection (any manifest photo) and rung runners:
  - upstream: the stock path with the preflight outside timing, as in the Kodak runner;
  - native-serial;
  - native-overlap;
  - tiled 512 and 256 with 1, 2 and 4 workers;
  - FP16 synthesis;
  - the Kodak batch, serial against K workers.
- **The page is rebuilt** from the design system.

## Testing

- The integration test grows to one real CLIC photo through every rung: exactness verdicts, per-tile times, and an FP16 PSNR within 0.01 dB of exact.
- The server, recording and export tests still pass, with updates for streaming.
- Playwright: loading, mid-race and finished states at 1280x720 and 1920x1080; replay and export.
- Live GPU run after the campaign.

## Left to the builder

- SSE or polling.
- The exact type scale values.
- Thumbnail sizes.
- Phase colour values within the constraints.
- Whether the Kodak throughput section reuses the existing race code.

## Decisions after the builder check (controller's calls, open to the user's correction)

1. **The rungs: fixed, with one change per rung.**
   1. Stock HPCM, the upstream path. Every file is preflighted once outside timing, as in `scripts/evaluate_parallel_decoding.py`.
   2. + native rANS decoder (`native-serial`).
   3. + CPU/GPU overlap (`native-overlap`, the best exact single-image decoder).
   4. + split into 512 px tiles, decoded by 1 worker. This shows the cost of tiling alone.
   5. + 4 workers on those tiles.
   6. 256 px tiles with 4 workers, an alternative to rung 5.
   7. FP16 synthesis on rung 3 (changes pixels).

   Workers and tile size are not free controls; the rung list is the story.
2. **Exactness per rung.**
   - Rungs 2, 3 and 7 decode the same whole file as rung 1. Rungs 2 and 3 must be `torch.equal` to rung 1's image. Rung 7 shows "not bit-exact" with its PSNR against the source next to rung 3's.
   - Rungs 5 and 6 are compared with the serial (1-worker) decode of their own tiled file. That reference decode always runs, untimed when rung 4 is not ticked.
   - Rung 4 shows the cost of the different file: tiled bytes against whole bytes, and PSNR against the source.
3. **Section 2 phases.**
   - The race bars come only from clean timed decodes.
   - The phase anatomy comes from one extra instrumented pass on this run, labelled "instrumented pass, not the timed one". It uses the `hpcm_parallel` timeline: `decode_batch` with B = 1, which is exactly native-overlap, for the whole image, and `decode_tiled` for tiles.
   - Stock and native-serial have no phase hooks, and `hpcm_codec` stays unchanged. Their explanation uses only the measured totals: native minus stock is the entropy-decoder gain, and overlap minus native is the hidden CPU time.
   - No acceleration claim rests on the instrumented pass.
4. **Photos.**
   - CLIC from `docs/clic2020-native-manifest.json`, Tecnick from `data/tecnick-research/manifest.json`, each sha256-checked before use.
   - Thumbnails are made on the CPU from the originals and cached in the session directory; the picker is a scrollable grid of the chosen set.
   - Picking a photo encodes it whole, as 512 tiles and as 256 tiles under the GPU lock, with a step-by-step loading state, and saves the files under `files/<dataset>/`. Re-picking reuses the saved files after checking their digests. Files are never overwritten.
5. **Recordings.**
   - One race is one run directory: the photo, the ticked rungs, the results, the instrumented phases and the images. It uses recording format version 2.
   - The page reads version 2 only. A version 1 session is refused with a clear message.
   - The API is `POST /api/race {dataset, photo, rungs}` (202 with a run id), then live progress through polling `GET /api/race/<id>`, or SSE (builder's choice), then the finished run in `/api/session`.
   - The existing GPU lock, busy and 503 rules carry over.
   - Replay and export play saved races.
6. **Reference ticks, per photo.**
   - For the photo in the race, the server reads the campaign's raw reports (`results/tiled-{clic,tecnick}-20261127-*` with a report.json; aborted runs are skipped) and takes that photo's per-process median for `whole`, `tiled-1-t512`, `tiled-4-t512` and `tiled-4-t256`. The tick is the median across processes, with the range shown on hover or focus.
   - Rungs the campaign did not time (stock, native-serial, FP16) get no tick, and the page says nothing about them.
7. **Throughput section (Kodak).**
   - Serial, then 2, 3 and 4 workers, all run live, with one `ParallelDecoder` per K built and warmed at startup.
   - The plateau from 3 to 4 is part of the lesson.
   - Reference ticks come from the Kodak aggregate (`speedup_vs_serial`, reporting split).
