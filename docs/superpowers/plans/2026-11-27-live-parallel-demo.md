# Live Parallel Decoding Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one command that opens a browser page with three acts: a live serial-versus-4-worker race on the 24 Kodak photos, whole-versus-tiled decoding of one CLIC photo, and the repeated-measurement result. It records every live run, so the page can be replayed without a GPU or exported to one offline HTML file.

**Architecture:** There are four parts:
1. `hpcm_demo/measure.py` runs real GPU passes and returns act data plus image bytes.
2. `hpcm_demo/recording.py` stores each run in a new directory, loads the latest run of each act, and exports a self-contained HTML file.
3. `hpcm_demo/server.py` is a stdlib HTTP server. It runs a measurement per click under a non-blocking GPU lock and serves recordings.
4. `hpcm_demo/page/` is a vanilla-JS player that animates recorded times on a shared clock.

`scripts/demo_live.py` is the entry point.

**Tech Stack:** Python 3.10, PyTorch 2.5.1 (`.venv`), PIL, numpy and the stdlib (`http.server`, `fcntl`, `webbrowser`, `json`, `base64`). On the page: HTML, CSS, vanilla JS and inline SVG. No new dependencies, no CDN.

**Spec:** `docs/superpowers/specs/2026-11-27-live-parallel-demo-design.md` (approved, d385a10)

## Global Constraints

- **Dependencies.** None new. matplotlib is not installed and stays that way. The page uses no external URL of any kind, because it must work offline.
- **Never modify** `hpcm_parallel/`, `hpcm_codec/`, `hpcm_bench/`, `hpcm_research/`, `third_party/`, checkpoints, the evaluation scripts, or any existing `results/` directory. New output goes to new directories; never overwrite.
- **Fixed values.**
  - checkpoint `hpcm-base-mse-0.0067` through `ResearchHpcmSession`;
  - `WORKERS = 4`, `TILE = 512`;
  - Kodak: `docs/kodak-manifest.json` (24 photos);
  - CLIC: `docs/clic2020-native-manifest.json`, first photo by default.
- **GPU work** happens only inside a non-blocking `fcntl.flock` on `<repo>/.superpowers/gpu.lock`, held only for the measurement. During development every CUDA command runs under `flock /home/swl/projects/image_decompression_proj/.superpowers/gpu.lock`. A reporting campaign holds that lock until about 01:00 on 2026-11-28.
- **Measure, then play.** The serial and parallel passes run one after the other, never at the same time. Every animated time comes from a recorded real run.
- **Exact page copy** (verbatim):
  - "Both runs were measured live just now, one after the other on this GPU, and are shown side by side on a shared clock."
  - Act 3 label: "3 fresh processes; repeated measurements; not this live run".
  - Missing data: "not available".
- **Identity.** The claim is `torch.equal` on full-resolution decoded tensors, shown as "N/24 identical (torch.equal on the decoded tensors)". The difference images are illustration only.
- **Images and size.** Display images are JPEG (quality 90). Seam crops are lossless PNG. The exported HTML must be under 25 MB.
- **Phase colours** (Okabe-Ito):
  - hyper `#CC79A7`, prior `#0072B2`, rans `#D55E00`, synthesis `#009E73`;
  - serial lane `#999999`;
  - light background.
- **No emojis** anywhere: code, page, commits.
- **Commits.** `git -c user.name=swl -c user.email=garvit673@gmail.com commit ... -- <paths>`, with an explicit pathspec, no trailers, never push.
- **AGENTS.md.** Real photographs, saved files reread, exact comparison. Unit fixtures only for format and HTTP boundaries, never as decoder results.

## Recording format (version 1), shared by Tasks 1-4

The `results/demo-live-<YYYYmmdd-HHMMSS>/` session directory contains:
- `files/`: the saved `.hpcm` and `.hpcmt` files;
- `run-<NN>-<act>/`, one per click, where `<act>` is `race` or `tiles`.

Each run directory holds `recording.json` plus its images.

```json
{"version": 1, "act": "race",
 "meta": {"created": "ISO-8601", "checkpoint_sha256": "...", "gpu": "torch.cuda.get_device_name()", "source_revision": "git HEAD"},
 "race": {"workers": 4, "serial_wall_ms": 0.0, "parallel_wall_ms": 0.0, "identical": 24,
          "photos": [{"id": 1, "thumb": "race/thumb-01.jpg", "diff": "race/diff-01.jpg", "identical": true,
                      "serial": [0.0, 0.0], "parallel": [0.0, 0.0], "worker": 0}],
          "phases": [["prior", 0, 2, 0.0, 0.0]]}}
```

`phases` entries are `[phase, photo_index, worker, start_ms, end_ms]` from the parallel pass. All times are in ms from that pass's t0. t0 is taken after `torch.cuda.synchronize()` just before the pass, and the wall time is t0 to the synchronized end.

```json
{"version": 1, "act": "tiles", "meta": {},
 "tiles": {"image": "manifest path", "hw": [900, 1440], "tile": 512, "workers": 4,
           "whole": {"img": "tiles/whole.jpg", "wall_ms": 0.0, "bytes": 0, "psnr_db": 0.0},
           "tiled": {"img": "tiles/tiled.jpg", "wall_ms": 0.0, "bytes": 0, "psnr_db": 0.0, "shape_ok": true,
                     "tiles": [{"top": 0, "left": 0, "h": 512, "w": 512, "start_ms": 0.0, "end_ms": 0.0, "worker": 0}]},
           "seams": [{"x": 512, "y": 450, "size": 96, "whole": "tiles/seam-whole-0.png", "tiled": "tiles/seam-tiled-0.png"}]}}
```

`load_session` returns `{"version": 1, "race": <latest race act or absent>, "tiles": <latest tiles act or absent>, "meta": {...}}`. Every image path in it is rewritten to be relative to the session directory, for example `run-03-race/race/thumb-01.jpg`.

## Review Focus

1. **The GPU lock is held** (a campaign run or another process) when "Run" is clicked. Expected: a 503 with `{"error": "gpu busy", "replay": true}`, no measurement, and the server stays responsive. (Task 3 test.)
2. **A second click arrives while a measurement runs.** Expected: a 409 `busy`, and no second GPU pass. (Task 3 test.)
3. **A session with only one act recorded, or none.** Expected: the missing act shows "not available", with no exception in Python or JS. (Task 1 test, Task 4 check.)
4. **Aggregates that are missing, have a failed variant (no speedup), or have an undefined BD-rate.** Expected: Act 3 shows "not available", "FAILED" or "undefined: <reason>" text, and never draws a NaN or zero bar. (Task 4 check.)
5. **A projector at 1280x720.** Expected: each act fits without horizontal scrolling, and the thumbnails scale. (Task 4 check at 1280x720 and 1920x1080.)

---

### Task 1: Recording store and offline export

**Files:**
- Create: `hpcm_demo/__init__.py` (empty) and `hpcm_demo/recording.py`
- Test: `tests/test_demo_recording.py`

**Interfaces:**
- Produces:
  - `VERSION = 1`
  - `new_session_dir(results_root: Path) -> Path`: creates `results_root/demo-live-<YYYYmmdd-HHMMSS>` with `exist_ok=False`.
  - `write_run(session_dir: Path, act: str, data: dict, files: dict[str, bytes], meta: dict) -> Path`:
    - creates the next `run-<NN>-<act>`, with NN counting all runs in the session from 01;
    - writes `files` at their relative paths;
    - writes `recording.json` as `{"version", "act", "meta", act: data}`;
    - `act` must be `race` or `tiles`, else `ValueError`.
  - `load_session(session_dir: Path) -> dict`:
    - returns the latest run per act (highest NN);
    - raises `ValueError` on a version other than 1 or on malformed JSON;
    - a missing act key is absent from the result;
    - `meta` comes from the latest run.
  - `export_html(session_dir: Path, evidence: dict, page_dir: Path, out_file: Path) -> Path`:
    - reads `page_dir/index.html`, `app.js` and `style.css`;
    - replaces the exact string `<link rel="stylesheet" href="style.css">` with an inline `<style>`;
    - replaces `<script src="app.js"></script>` with an inline script that first sets `window.DEMO = {"mode": "export", "session": <load_session result with every image path replaced by a data: URI>, "evidence": evidence}`;
    - refuses an existing `out_file` (`FileExistsError`).

- [ ] **Step 1: Write the failing tests.** These are unit fixtures for the format boundary, built from tiny PIL images (8x8):
  - `test_session_dir_refuses_existing`
  - `test_write_run_numbers_runs_and_rejects_unknown_act`: two writes give `run-01-race` and `run-02-tiles`; act `"other"` raises `ValueError`.
  - `test_load_session_picks_latest_and_rewrites_paths`: race, race, tiles gives `session["race"]` from `run-02-race`, and `session["race"]["photos"][0]["thumb"] == "run-02-race/race/thumb-01.jpg"`.
  - `test_load_session_missing_act_is_absent`: race only gives `"tiles" not in session`.
  - `test_load_session_rejects_other_version`: a `recording.json` with version 2 raises `ValueError`.
  - `test_export_inlines_everything_and_refuses_overwrite`. It uses a minimal `page_dir` fixture containing the two exact tag strings. Assert that:
    - the output contains no `src="app.js"`, no `href="style.css"` and no `run-0` image paths;
    - it contains `data:image/jpeg;base64,`;
    - it contains `window.DEMO`;
    - a second call raises `FileExistsError`.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_demo_recording -v`. Expected: ImportError.
- [ ] **Step 3: Implement** `hpcm_demo/recording.py` per the Interfaces. Data URIs: `.png` maps to `image/png` and `.jpg` to `image/jpeg`. Path rewriting covers the keys `thumb`, `diff`, `img`, `whole` and `tiled` (string values) anywhere in the act data.
- [ ] **Step 4: Run Step 2's command.** Expected: 6 tests OK.
- [ ] **Step 5: Commit** `feat: add live demo recording store and offline export`.

### Task 2: Real measurements (GPU)

**Files:**
- Create: `hpcm_demo/measure.py`
- Test: `tests/integration/test_demo_live.py`

**Interfaces:**
- Consumes:
  - Task 1's `write_run` and `load_session`;
  - `ResearchHpcmSession` (`.encode_file`, `.decode(blob).image`, `.checkpoint_sha256`);
  - `hpcm_parallel.scheduler.ParallelDecoder(session, 4)`: `.decode_all(blobs, timeline=list)` returns results in order, each with `image`, `error`, `worker`, `start_ns`, `end_ns`; the timeline receives `(phase, item, start_ns, end_ns)`;
  - `hpcm_parallel.tiles`: `encode_tiled(session, x, 512)`, `decode_tiled(decoder, blob)` returning `{'image', 'tiles': [results]}`, and `tile_grid(H, W, 512)`.
- Produces:
  - constants `CHECKPOINT`, `WORKERS = 4`, `TILE = 512`;
  - `prepare(session, decoder, files_dir: Path) -> dict`:
    - encodes the 24 Kodak photos (manifest order) and the first CLIC photo, whole and tiled, as saved files, then rereads them;
    - warms up the serial, parallel and tiled paths;
    - returns `{'kodak': [{'id': int, 'blob': bytes}], 'clic': {'path': str, 'hw': [H, W], 'original': Tensor[1,3,H,W] cuda, 'whole_blob': bytes, 'tiled_blob': bytes}}`.
  - `measure_race(session, decoder, kodak) -> tuple[dict, dict[str, bytes]]`: the `race` data and its files, in the recording format.
  - `measure_tiles(session, decoder, clic) -> tuple[dict, dict[str, bytes]]`: the `tiles` data and its files.
  - `meta(session) -> dict`.

- [ ] **Step 1: Write the failing integration test** (real photographs, real encode, saved files). Set up the session, the decoder and `prepare` once, in a temp directory.
  - `test_race_is_exact_and_times_are_consistent`:
    - `race["identical"] == 24`, and every `photos[i]["identical"]` is true;
    - every interval satisfies 0 <= start <= end <= its pass wall (plus 1 ms tolerance);
    - workers are in `range(4)`;
    - 24 thumbnail and 24 diff files exist;
    - every diff image is all zero, by PIL `getextrema()` per band.
  - `test_tiles_cover_the_photo_and_match_the_grid`:
    - `shape_ok` is true;
    - `len(tiled["tiles"]) == len(tile_grid(H, W, 512))`;
    - every tile `end_ms <= tiled["wall_ms"] + 1`;
    - `whole["bytes"] == len(whole_blob)` and `tiled["bytes"] == len(tiled_blob)`;
    - at least one seam, and each seam's PNG decodes.
  - `test_recording_round_trip`: `write_run` both acts, then `load_session` returns both, with version 1.
- [ ] **Step 2: Run** `.venv/bin/python -m py_compile tests/integration/test_demo_live.py`. Expected: OK. The GPU run waits for Task 5, because the campaign holds the GPU. Do not run CUDA now.
- [ ] **Step 3: Implement** `hpcm_demo/measure.py`.
  - The race serial pass is the same per-photo loop as `scripts/demo_parallel.py:156-164`, with times relative to t0. `diff` is `((serial - parallel).abs() * 50).clamp(0, 1)` rendered to JPEG.
  - Thumbnails are 256 px on the long side.
  - Tiles: per-tile times come from `decode_tiled(...)['tiles'][k]['start_ns' / 'end_ns' / 'worker']`, in tile_grid order.
  - Seams are 96-px lossless PNG crops centred on each interior vertical boundary at the image's middle row. Use at most 3.
  - PSNR as in `demo_parallel.py:209-210`.
- [ ] **Step 4: Run** `.venv/bin/python -m py_compile hpcm_demo/measure.py`. Expected: OK.
- [ ] **Step 5: Commit** `feat: add real-photo measurements for the live demo`.

### Task 3: Server and command

**Files:**
- Create: `hpcm_demo/server.py` and `scripts/demo_live.py`
- Test: `tests/test_demo_server.py`

**Interfaces:**
- Consumes:
  - Task 1's `new_session_dir`, `write_run`, `load_session` and `export_html`;
  - Task 2's `prepare`, `measure_race`, `measure_tiles` and `meta`, imported only in live mode;
  - Task 4's `hpcm_demo/page/`.
- Produces:
  - `class GpuBusy(Exception)`
  - `gpu_lock(path: Path)`: a context manager taking `fcntl.flock(LOCK_EX | LOCK_NB)`; raises `GpuBusy` if the lock is held; creates the parent directory if missing.
  - `class DemoState`, with fields `session_dir: Path`, `runners: dict[str, Callable[[], tuple[dict, dict, dict]]] | None` (act to `(data, files, meta)`; None in replay mode), `evidence: dict` and `lock_path: Path`.
  - `make_server(state: DemoState, port: int = 0) -> ThreadingHTTPServer`, bound to `127.0.0.1`. Routes:
    - `GET /`, `/app.js`, `/style.css`: from `hpcm_demo/page/`;
    - `GET /api/session`: `{"mode": "live"|"replay", "session": load_session(...)}`;
    - `GET /api/evidence`;
    - `GET /files/<rel>`: a file under `session_dir` only. Resolve the path and require it to stay inside, else 404.
    - `POST /api/run/<race|tiles>`:
      - 404 in replay mode;
      - 409 `{"error": "busy"}` while another run holds the in-process lock;
      - 503 `{"error": "gpu busy", "replay": true}` on `GpuBusy`;
      - otherwise run the act's runner inside `gpu_lock`, then `write_run`, then respond 200 with the new `/api/session` body.
  - `scripts/demo_live.py`, with options `[--replay DIR | --export DIR --out FILE] [--port N] [--no-browser] [--evidence FILE ...]`. The default `--evidence` is `results/parallel-decoding-aggregate-20261127.json` and `results/tiled-decoding-aggregate-20261127.json`; each missing file loads as null.
    - Live mode: `new_session_dir(ROOT/'results')`, then the session, then `ParallelDecoder(session, 4)`, then `prepare(..., session_dir/'files')` under `gpu_lock` (it exits with a clear message if the GPU is busy), then serve and open the browser.
    - `--export` writes the file and exits.

- [ ] **Step 1: Write the failing tests** (CPU only). Runners here are HTTP-boundary fixtures that write tiny images. They are never used as decoder results.
  - `test_run_refused_while_gpu_lock_held`: hold the lock in the test, POST `/api/run/race`, and get 503 with `replay` true; the runner was not called.
  - `test_second_run_while_busy_is_409`: a runner that blocks on an Event, two concurrent POSTs, one 409; exactly one call.
  - `test_replay_mode_cannot_run`: 404.
  - `test_files_route_blocks_traversal`: `GET /files/../../etc/passwd` and an encoded `%2e%2e` variant both give 404.
  - `test_session_reflects_latest_run`: after two race POSTs, `/api/session` shows `run-02-race` paths.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_demo_server -v`. Expected: ImportError.
- [ ] **Step 3: Implement** `hpcm_demo/server.py` and `scripts/demo_live.py`.
- [ ] **Step 4: Run Step 2's command.** Expected: 5 tests OK. Then run `.venv/bin/python scripts/demo_live.py --help` and expect exit 0.
- [ ] **Step 5: Commit** `feat: add live demo server and command`.

### Task 4: The player page

**Files:**
- Create: `hpcm_demo/page/index.html`, `hpcm_demo/page/app.js` and `hpcm_demo/page/style.css`

**Interfaces:**
- Consumes:
  - the recording format above;
  - `window.DEMO` (export mode), else `GET /api/session` and `/api/evidence`;
  - `POST /api/run/<act>` (Task 3);
  - the aggregate schema in `.superpowers/sdd/2026-11-20-parallel-hpcm-decoding/aggregate-schema.md`.
- Produces:
  - an `index.html` containing exactly `<link rel="stylesheet" href="style.css">` and `<script src="app.js"></script>` (Task 1 inlines those two strings);
  - image URLs built as `/files/<path>` in live and replay mode, and used as given in export mode.

- [ ] **Step 1: Build Act 1 (race).** Two panels side by side:
  - left "Serial: native-overlap, one photo at a time";
  - right "Parallel: 4 workers, same GPU".

  Each panel has a 6x4 thumbnail grid (empty slots until the photo's end time), a running clock and "n/24", and a lane strip: one grey lane for serial, 4 worker lanes for parallel coloured by phase. Play both on one clock at real speed with `requestAnimationFrame`. At the end, show a banner with both wall times, img/s and the speedup, then the exact measured-live sentence. "Check pixels" swaps the right grid to the diff images and shows "N/24 identical (torch.equal on the decoded tensors)".
- [ ] **Step 2: Build Act 2 (tiles).**
  - **Left:** the whole image appears at `whole.wall_ms`.
  - **Right:** each tile's region of `tiled.img` is revealed at its `end_ms`, with a thin grid overlay.
  - **Then:** a seam zoom showing the PNG crops side by side at 4x with `image-rendering: pixelated`, and a caption with bytes and PSNR for both, plus "tiling is a different file: small rate and quality cost".
- [ ] **Step 3: Build Act 3 (results).** Use inline SVG and plot the Kodak reporting split by default; a toggle shows "development (seen before)".
  - **Throughput chart:**
    - one bar per variant, at the median, with a min-max whisker and a dashed line at `serial-session` = 1.0x;
    - p50 latency as text beside each bar;
    - controls (`upstream-serial`, `native-serial`, `processes-*`) drawn grey.
  - **Tile chart:** BD-rate % on x against speedup vs whole on y, one point per dataset and tile size for `tiled-4`; an undefined BD-rate is shown as text.
  - **Labels and gaps:** the exact Act 3 label. A missing aggregate or a variant with failures shows "not available" or "FAILED (n records)".
- [ ] **Step 4: Add the controls.**
  - Buttons: Run race, Run tiles, Results and Replay. Run is hidden in replay and export mode.
  - Space and ArrowRight advance the act; R runs the current act; P replays.
  - Show a busy state during a run.
  - On a 503, show "GPU busy (another job holds it); showing the last recording" and replay.
- [ ] **Step 5: Verify the layout with a preview session.**
  - Write a scratchpad-only preview session with Task 1's `write_run`. Use timings from the real earlier run `results/demo-20261127-150854/demo.json` and that run's PNGs.
  - Thumbnails may come from the source photos, and per-tile times may be the tiled wall time split evenly.
  - Label the page "LAYOUT PREVIEW, not a measurement". Never write it under `results/` and never commit it.
  - Serve it with `scripts/demo_live.py --replay <dir> --no-browser --port 8790`. Take Playwright screenshots of each act, mid-animation and at its end, at 1280x720 and 1920x1080.
  - Check Act 3 with the real Kodak aggregate if present, and with a scratchpad fixture that has one failed variant and one undefined BD-rate.
  - Fix until there is no horizontal scroll and no console error.
- [ ] **Step 6: Commit** `feat: add live demo player page`.

### Task 5: Live GPU verification (controller-scheduled, in a campaign gap or after the campaign)

**Files:** none changed unless a defect is found. A fix goes to the owning task's files, through review.

- [ ] **Step 1:** Under the GPU lock, run `.venv/bin/python -m unittest tests.integration.test_demo_live -v`. Expected: 3 tests OK.
- [ ] **Step 2:** Under the GPU lock, start `.venv/bin/python scripts/demo_live.py --no-browser --port 8791`. POST `/api/run/race` and then `/api/run/tiles` with curl. Expected:
  - both return 200;
  - `run-01-race` shows `identical` 24;
  - `run-02-tiles` shows `shape_ok` true.
- [ ] **Step 3:** Take Playwright screenshots of all three acts from that real session, mid-animation and at the end of each act.
- [ ] **Step 4:** Run `.venv/bin/python scripts/demo_live.py --export <session> --out <session>/demo.html`. Expected: under 25 MB, and it opens and plays from a `file://` copy served over http.
- [ ] **Step 5:** Record the session path, the numbers and the screenshots in the ledger.
