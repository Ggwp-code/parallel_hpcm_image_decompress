# Live parallel decoding demo: design

Status: approved by the user 2026-11-27 ("build it right now, we can run it later on the gpu"). It replaces the static results page as the class demo. The existing `scripts/demo_parallel.py` is committed and reviewed (06b09c1); this design builds on it.

## Why

This is the demo for the parallel computing class project.
- The user's view of the current demo: a terminal run followed by a static report page is "fragmented". A class demo has to be one cohesive thing, and not numbers-only.
- The user's reference is their own earlier project, `~/Downloads/cgvr`. It shows the same input with the baseline on the left and the new method on the right, and the audience watches the difference happen as a process. Its own demo docstring says the result is "the one result a static figure cannot carry".

## What the audience should see

1. The same 24 photos decode two ways: today's best exact decoder (one photo at a time) on the left, 4 parallel workers on the same GPU on the right. The right side finishes first, and the page then proves the pixels are identical.
2. One large photo decodes whole on the left and as tiles on the right, with tiles popping in as workers finish them. Then a close-up of the price: a visible seam and a slightly larger file.
3. The repeated-measurement result as one picture, with its ranges, so the audience sees it was not a lucky run.

## Goals, non-goals, anti-goals

**Goals**
- One command, one browser page, three acts, driven by clicks or keys.
- Live decoding on the laptop GPU.
- A replay fallback built from a recorded real run that needs no GPU, and an export to a single offline HTML file that can be shared or published.

**Non-goals**
- No change to `hpcm_parallel/`, the evaluation scripts, the codec, or the checkpoints.
- No new Python dependencies (matplotlib is not installed and stays uninstalled), and no CDN or internet; the classroom may be offline.
- No phone layout beyond "readable".

**Anti-goals: failure even if it runs**
- Running the serial and parallel decoders at the same time on the GPU and calling that a race. They would contend for the GPU and the comparison would be unfair.
- Any animation timing that did not come from a real measured run.
- Presenting the live numbers as the result; the headline is the repeated measurements.
- Fake fallback data. A missing recording or missing aggregate shows "not available", never placeholder numbers.
- A pixel-identity claim not backed by `torch.equal` on real decoded tensors from that run.
- Emojis anywhere.

## Constraints

- **Hardware.** RTX 3070 Laptop (8 GB), Python 3.10, PyTorch 2.5.1, `.venv`; stdlib plus what `.venv` already has (torch, numpy, PIL).
- **GPU availability.** The reporting campaign holds the GPU until about 03:00 on 2026-11-28. Building can proceed now. Any GPU run during development takes `flock .superpowers/gpu.lock`. Live GPU testing happens after the campaign.
- **AGENTS.md.** Real photographs, real encode to saved files, reread, native decode, exact comparison. The Kodak manifest and the CLIC manifest only.

## Approaches considered

1. **Live local web app with a replay fallback (chosen).** A Python stdlib HTTP server drives the real decoders, and a single page plays the acts. Live on stage when the laptop is there; replay or an exported file when it is not. Most convincing, at the cost of a small server.
2. **Replay-only page or video, like `figures/demo.py` in the reference repo.** Works anywhere and looks identical every time, but nothing is live, which is weaker in a class about parallel computing.
3. **Terminal UI.** Rejected: it is numbers-only, which is what the user objected to.

I recommended option 1. The user replied "continue the work", which I took as going with it.

## Design

### Run model: measure, then play

Each act first runs real decodes on the GPU, one pass at a time in the same warmed-up session: the serial pass, then the parallel pass. It records per-photo (or per-tile) start and end times, worker IDs, phase timelines and outputs. The page then plays both runs side by side, on a shared clock, at real speed.

Why play rather than stream:
- Two passes cannot share the GPU fairly at once.
- `ParallelDecoder.decode_all` returns all of its results at the end of a batch, and the library stays unchanged.

The page states this in one line: "Both runs were measured live just now, one after the other on this GPU, and are shown side by side on a shared clock." The same player plays a saved recording.

### Act 1: the race (24 Kodak photos)

```
  SERIAL  native-overlap, one at a time        PARALLEL  4 workers, same GPU
  [img][img][img][ .. ][ .. ][ .. ]            [img][img][img][img][img][ .. ]
  [ .. ][ .. ][ .. ][ .. ][ .. ][ .. ]  x4     [img][ .. ][ .. ][ .. ][ .. ][ .. ]  x4
   9/24      t = 1.5 s                          12/24      t = 1.5 s
  [ one lane, bars appear as photos finish ]   [ worker 0..3 lanes, phase colours ]

  Finished: serial 3.9 s (6.1 img/s)  |  parallel 3.1 s (7.7 img/s)  |  1.27x
  [ Check pixels ]  -> difference |serial - parallel| per photo, amplified: all black
                       "24/24 identical (torch.equal on the decoded tensors)"
```

- Thumbnail slots fill at each photo's recorded completion time.
- Lanes draw as the clock advances: serial is one lane; parallel has 4 worker lanes, coloured by phase (hyperprior, prior, rANS, synthesis).
- The identity check compares the full-resolution decoded tensors of the two passes, as `demo_parallel.py` does. The difference view is derived from those same tensors.

### Act 2: tiles (one CLIC photo)

- **Left:** the whole-image decode. Its slot stays empty until the decode's end time, then the image appears.
- **Right:** the 512-px tiled file decoded with 4 workers. Each tile appears at its recorded completion time, with the tile grid overlaid.
- **Then:** a draggable magnifier, or a fixed zoom, across a tile boundary, whole against tiled. The caption gives the file bytes and PSNR for both, and says that tiling is a different file with a small rate and quality cost.
- The photo defaults to the first CLIC manifest photo, as in the current demo (left to the builder: see below).

### Act 3: the measured result

- Reads `results/parallel-decoding-aggregate-20261127.json` and `results/tiled-decoding-aggregate-20261127.json` when they exist.
- **Kodak:** a throughput chart, one bar per variant: the median across 3 fresh processes, a min-max whisker, a baseline line at 1.0x, and p50 latency shown beside each bar.
- **Tiles:** speedup against BD-rate cost, per tile size and dataset.
- Labelled "3 fresh processes; repeated measurements; not this live run". If an aggregate is missing, the act says so and draws nothing.

### Recording, replay, export

- Every live run writes a recording to a new `results/demo-live-<timestamp>/`, never overwriting. It holds a JSON of times, worker IDs, phases, check results and checkpoint digest, plus JPEG thumbnails and the tile images.
- `--replay <dir>` serves the page from a recording without touching the GPU.
- `--export <dir>` writes one self-contained offline HTML file: images embedded, the player and Act 3 included.

### Command and controls

- `.venv/bin/python scripts/demo_live.py`:
  1. loads the 0.0067 checkpoint (digest-verified through `ResearchHpcmSession`);
  2. encodes the photos to saved files and rereads them;
  3. warms up;
  4. serves `http://127.0.0.1:<port>` and opens the browser.
- Buttons: Run race, Run tiles, Results, and Replay last recording. Space or the arrow keys advance for a presenter.
- **GPU safety:** live runs refuse to start while the shared GPU lock is held (for example by a campaign run), and offer replay instead.

## Testing

- **Real run, after the campaign.** One live GPU run of all acts on real photos. Its recording must show 24/24 identical through `torch.equal`, and the tile image must have the original dimensions.
- **Replay.** A CPU-only check that `--replay` and `--export` reproduce the page from that recording.
- **Visual.** Playwright screenshots of each act, mid-animation and at its end.
- Pure layout logic needs no unit tests. Any non-trivial parser (the recording format) gets one small check.

## Decisions after the builder check (controller's calls, open to the user's correction)

1. **Where the times come from.**
   - Act 1 serial: the existing per-photo loop.
   - Act 1 parallel: each `decode_all` result's `start_ns`, `end_ns` and `worker`.
   - Act 2: `decode_tiled(...)['tiles']`, which carries those same fields per tile.
   - No hooks are added to `hpcm_parallel/`.
2. **The clock.**
   - Each pass's t0 is taken after a `torch.cuda.synchronize()` just before the pass starts. The headline time for a pass is its wall span from t0 to the synchronized end, the same definition as `demo_parallel.py`.
   - Slot fills and lane bars are drawn at (end_ns - t0) and (start_ns - t0) on that same clock, so the banner and the drawing always agree.
   - Warm-up is excluded and happens at startup.
3. **Every click is a fresh live measurement.**
   - "Run race" and "Run tiles" each run new GPU passes (about 10 s for the race), then play them.
   - While measuring, the page shows a busy state, and a second click is ignored.
   - Each click writes its own recording directory.
   - Startup only loads, encodes, rereads and warms up.
4. **The GPU lock.**
   - Each measurement takes a non-blocking `flock` on `.superpowers/gpu.lock`, holds it only for that measurement, and releases it before playback.
   - If the lock is held, the page says the GPU is busy and offers "Replay last recording". The server never holds the lock while idle.
5. **The identity check.**
   - The claim is `torch.equal` on the full-resolution decoded tensors of the two passes: "24/24 identical", computed during the measurement.
   - The difference images (amplified |serial - parallel|) are rendered at measurement time into the recording, as illustration only. Replay and export can show them without a GPU.
6. **Act 3 data.**
   - The schema is `.superpowers/sdd/2026-11-20-parallel-hpcm-decoding/aggregate-schema.md`, which the aggregator (33ba728) produces.
   - **Kodak chart:** plots the reporting split. The development split is available as a toggle, labelled "development (seen before)". The baseline is `serial-session` at 1.0x. The controls (upstream, native-serial, processes) are shown greyed as controls.
   - **Tile chart:** covers CLIC and Tecnick, both tile sizes, using variant `tiled-4` (and `lockstep-4` only if exact). The x axis is BD-rate cost in percent and the y axis is speedup against whole. An undefined BD-rate is drawn as text with its reason, not as a point.
   - Act 3 is built against the schema now and checked against the real aggregates after the campaign.
7. **Checkpoint digest.** `ResearchHpcmSession` already verifies the registry digest and the preserved baseline checkpoint (`verify_checkpoint`). The recording stores `checkpoint_sha256`, and nothing more is needed.
8. **Export size and image formats.**
   - Display images are high-quality JPEG.
   - The seam magnifier uses lossless PNG crops (a full-resolution region around each tile boundary, whole and tiled), so no compression artifact can fake or hide a seam.
   - Target: under 25 MB for the exported file.
9. **The seam.**
   - A fixed zoom on a real tile boundary, with an optional drag along that boundary.
   - The photo is the first CLIC manifest photo unless it shows no seam. Any other choice is named in the recording and the caption.
10. **The recording format.** It carries a `version` field. A section missing from a recording (for example a race-only recording) shows "not available". One small check reads a real recording.

## Left to the builder

- The port.
- Thumbnail size and format.
- Styling, within the constraints: readable on a projector, colour-blind-safe phase colours, light background.
- Whether to show a progress spinner during the measurement phase.
- Which CLIC photo to use, if the first one shows no visible seam.
- How much of `demo_parallel.py` to reuse or fold in. The old static demo may stay as is.
