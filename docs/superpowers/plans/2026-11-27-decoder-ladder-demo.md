# Decoder Ladder Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the three-act demo page with one page whose centre is a decoder ladder. You pick a CLIC or Tecnick photo, tick rungs (stock HPCM, native rANS, overlap, tiles, workers, FP16), race them live one at a time on the GPU, and watch the photo decode. A smaller live Kodak throughput section and per-photo reference ticks from the campaign sit below it.

**Architecture:** The existing `hpcm_demo` server, recording store and GPU lock stay. New and changed modules:
- `photos.py`: the catalogue, digest checks and thumbnails (CPU);
- `reference.py`: the campaign ticks (CPU);
- `recording.py`: format version 2;
- `ladder.py`: the GPU work, which replaces `measure.py`;
- `server.py`: becomes a small job API (prepare, race, kodak) with polled progress;
- the page: rebuilt against `hpcm_demo/DESIGN.md`.

**Tech Stack:** Python 3.10, PyTorch 2.5.1 (`.venv`), PIL, numpy and the stdlib `http.server`. On the page: vanilla JS, CSS variables and inline SVG. No new dependencies, no CDN, system fonts only.

**Spec:** `docs/superpowers/specs/2026-11-27-decoder-ladder-demo-design.md` (approved, fd5bc9e). It builds on `2026-11-27-live-parallel-demo-design.md`.

## Global Constraints

- **Never modify** `hpcm_parallel/`, `hpcm_codec/`, `hpcm_bench/`, `hpcm_research/`, `third_party/`, checkpoints, the evaluation scripts, or any existing `results/` directory. New output goes to new paths; never overwrite (`open(..., 'xb')`, `mkdir(exist_ok=False)`).
- **Checkpoint:** `hpcm-base-mse-0.0067` through `ResearchHpcmSession`.
- **Manifests:**
  - CLIC: `docs/clic2020-native-manifest.json` (41);
  - Tecnick: `data/tecnick-research/manifest.json` (100);
  - Kodak: `docs/kodak-manifest.json` (24);
  - every photo is sha256-checked against its manifest before use.
- **GPU work** happens only inside `server.gpu_lock` (a non-blocking flock on `<repo>/.superpowers/gpu.lock`), held for the whole job. During development every CUDA command runs under `flock /home/swl/projects/image_decompression_proj/.superpowers/gpu.lock`. The reporting campaign holds that lock until about 01:40 on 2026-11-28; until then, no CUDA.
- **Rungs** (fixed ids and order), each with exactly this label:
  - `stock`: "Stock HPCM"
  - `native`: "+ native rANS decoder"
  - `overlap`: "+ CPU/GPU overlap"
  - `tiles512-1`: "+ split into 512 px tiles, 1 worker"
  - `tiles512-4`: "+ 4 workers on those tiles"
  - `tiles256-4`: "256 px tiles, 4 workers"
  - `fp16`: "FP16 synthesis (changes pixels)"
- **Fairness:** rungs run one after another, never at the same time. Each timed decode gets one untimed warm-up on the same thread first. Times come from `torch.cuda.synchronize()`-bracketed `time.monotonic_ns()`.
- **Exactness:**
  - `native` and `overlap` must be `torch.equal` to `stock`'s image;
  - `tiles512-4` must be `torch.equal` to the serial (1-worker) decode of the 512 tiled file, and `tiles256-4` to that of the 256 tiled file; that reference decode always runs, untimed if its rung is not ticked;
  - `fp16` is never called exact; it records `psnr_db` beside `overlap`'s.
- **Page copy:**
  - race footer, verbatim: "Measured just now, one decoder at a time on this GPU, replayed side by side."
  - instrumented pass label, verbatim: "instrumented pass, not the timed one";
  - missing data: "not available".
- **Design rules from the user:**
  - no filler badges, no redundant tables, no random words;
  - no monospace without a reason;
  - the photo and race first and largest;
  - grouping by spacing;
  - a specific headline;
  - one accent colour;
  - consistent icons;
  - no embellishments;
  - headlines wrap well;
  - tabular numbers;
  - loading states;
  - motion only as feedback;
  - not a sales page.
- **No emojis.** Commits use `git -c user.name=swl -c user.email=garvit673@gmail.com commit ... -- <paths>`, with no trailers and never a push.

## Recording format version 2 (Tasks 1-4)

The session directory `results/demo-live-<YYYYmmdd-HHMMSS>/` contains:
- `files/<dataset>/<stem>.hpcm`, `<stem>.t512.hpcmt` and `<stem>.t256.hpcmt`: encoded once, then reused after a digest check against `files/<dataset>/<stem>.json`;
- `thumbs/<dataset>/<stem>.jpg`: 160 px on the long side, made on the CPU;
- `run-<NN>-race/` and `run-<NN>-kodak/`, each with a `recording.json` and its images.

```json
{"version": 2, "kind": "race", "meta": {"created": "ISO-8601 with offset", "checkpoint_sha256": "...", "gpu": "...", "source_revision": "..."},
 "photo": {"dataset": "clic", "stem": "zugr-108", "path": "data/...png", "hw": [1365, 2048],
           "files": {"whole": {"bytes": 0}, "t512": {"bytes": 0, "tiles": 12}, "t256": {"bytes": 0, "tiles": 48}}},
 "rungs": [{"id": "overlap", "label": "+ CPU/GPU overlap", "ms": 0.0, "img": "rungs/overlap.jpg", "psnr_db": 0.0, "file": "whole",
            "exact": {"against": "stock", "equal": true},
            "tiles": null,
            "reference": {"median_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "processes": 3}}],
 "anatomy": {"whole": [["prior", 0, 0, 0.0, 0.0]], "tiles512-4": [["prior", 3, 1, 0.0, 0.0]]},
 "seams": [{"x": 512, "y": 600, "size": 96, "whole": "seams/whole-0.png", "tiled": "seams/t512-0.png"}]}
```

- Rung `file` is `whole`, `t512` or `t256`.
- Tile rungs carry `"tiles": [{"top", "left", "h", "w", "start_ms", "end_ms", "worker"}]` in `tile_grid` order.
- `exact.against` is `null` for `stock`, for `tiles512-1`, and for `fp16`, which is never exact.
- `reference` is null when the campaign did not time that rung or photo.
- `anatomy` entries are `[phase, index, worker, start_ms, end_ms]` from the instrumented pass.

```json
{"version": 2, "kind": "kodak", "meta": {},
 "runs": [{"workers": 1, "wall_ms": 0.0, "identical": 24,
           "photos": [{"id": 1, "start_ms": 0.0, "end_ms": 0.0, "worker": 0, "thumb": "kodak/thumb-01.jpg"}]}],
 "reference": {"2": {"median": 1.17, "min": 1.17, "max": 1.19}}}
```

Worker count 1 is serial `session.decode`. `identical` counts `torch.equal` matches against the serial images.

`load_session(dir)` returns `{"version": 2, "races": [race, ...oldest first], "kodak": latest kodak or absent, "meta": latest}`, with image paths rewritten relative to the session and confined to it, exactly as version 1 does. A version 1 run raises `ValueError("recording version 1 is not supported by this page")`.

## Job API (Tasks 3-4)

| Request | Response |
| --- | --- |
| `GET /api/photos?dataset=clic\|tecnick` | `[{"stem", "path", "hw", "thumb": "/thumbs/<dataset>/<stem>.jpg", "prepared": bool}]` |
| `GET /thumbs/<dataset>/<stem>.jpg` | generated on first request (CPU), cached |
| `POST /api/jobs` with `{"kind": "prepare", "dataset", "stem"}`, `{"kind": "race", "dataset", "stem", "rungs": [ids]}` or `{"kind": "kodak", "workers": [1, 2, 3, 4]}` | 202 `{"id"}` |
| `GET /api/jobs/<id>` | `{"id", "kind", "state": "running"\|"done"\|"failed", "steps": [{"label", "state": "pending"\|"running"\|"done", "ms"}], "partial": {...}, "error"}` |
| `GET /api/session`, `GET /api/evidence`, `GET /files/<rel>` | as before |

`POST /api/jobs` error codes:
- 400 for an unknown dataset, photo or rung;
- 404 in replay mode;
- 409 while another job runs;
- 503 `{"error": "gpu busy", "replay": true}` when the lock is held.

The `partial` field holds finished rung results as they arrive, in the race format.

## Review Focus

1. **A photo whose tiled encode or decode runs out of GPU memory.** The race job fails with that rung's error shown on its row; the other rungs' results stay, and the server stays up. (Task 2 test via the per-rung error path; Task 4 check.)
2. **Picking another photo while a race is running.** 409 busy, the page shows the running job, and no second GPU job starts. (Task 3 test.)
3. **Re-picking a photo whose saved file was changed on disk.** The digest mismatch fails prepare with a clear error, and the file is never silently re-encoded or overwritten. (Task 1 test.)
4. **No campaign reports, or a photo absent from them.** Reference ticks are null and the page draws no tick. (Task 1 test, Task 4 check.)
5. **A projector at 1280x720 with Tecnick's 100 thumbnails.** The picker scrolls inside its own area, and the ladder and photo stay visible without page scrolling. (Task 4 check.)

---

### Task 1: Photos, reference ticks and recording version 2 (CPU)

**Files:**
- Create: `hpcm_demo/photos.py` and `hpcm_demo/reference.py`
- Modify: `hpcm_demo/recording.py`
- Test: `tests/test_demo_photos.py` and `tests/test_demo_reference.py`
- Modify: `tests/test_demo_recording.py`

**Interfaces:**
- Produces in `photos.py`:
  - `MANIFESTS = {'clic': ..., 'tecnick': ..., 'kodak': ...}`;
  - `catalog(dataset) -> list[dict]` with `stem`, `path`, `hw`, `sha256` and `split`, in manifest order;
  - `check(item) -> Path`: raises `ValueError` on a missing file or digest mismatch;
  - `thumbnail(item, cache_dir: Path) -> Path`: creates a 160 px JPEG once, never overwrites.
- Produces in `reference.py`:
  - `photo_ticks(dataset, path, results_root) -> dict[rung_id, {"median_ms", "min_ms", "max_ms", "processes"}]`: reads every `results/tiled-<dataset>-20261127-*` directory that has a report.json and no aborted.json. It takes that photo's per-process median from `photos['0.0067']` rows for `whole` (rung `overlap`), `tiled-1-t512` (rung `tiles512-1`), `tiled-4-t512` (rung `tiles512-4`) and `tiled-4-t256` (rung `tiles256-4`). Missing data gives an absent key.
  - `kodak_ticks(aggregate: dict | None) -> dict[str, range]`: from the reporting split's `speedup_vs_serial` of `threads-2`, `threads-3` and `threads-4`, keyed by worker count.
- Produces in `recording.py`:
  - `VERSION = 2`;
  - `write_run(session_dir, kind, data, files, meta)`, with kind `race` or `kodak`;
  - `load_session` per the format above;
  - `export_html` unchanged in contract.

- [ ] **Step 1: Write the failing tests.**
  - `test_catalog_sizes`: 41, 100 and 24.
  - `test_check_rejects_changed_file`: copy one real photo to a temp path, flip one byte, then `check` with the original item's sha256 raises `ValueError`.
  - `test_thumbnail_is_cached_and_small`: long side 160, and a second call returns the same path without rewriting it (same mtime).
  - `test_photo_ticks_from_real_campaign`: on the existing `results/tiled-clic-20261127-s1b`, for `docs/clic2020-native-manifest.json` photo 0, the `overlap` and `tiles512-4` ticks exist with `min_ms <= median_ms <= max_ms`. The aborted `-s1` directory is skipped (assert `processes` equals the count of valid directories). An unknown path gives `{}`.
  - `test_kodak_ticks_none_is_empty`.
  - Recording tests rewritten for version 2: race and kodak runs; latest kodak; races in order; version 1 rejected with the exact message; path confinement kept.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_demo_photos tests.test_demo_reference tests.test_demo_recording -v`. Expected: failures or ImportError.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run Step 2's command.** Expected: all OK.
- [ ] **Step 5: Commit** `feat: add ladder photo catalogue, campaign ticks and recording v2`.

### Task 2: Ladder measurements (GPU code, compile-checked now)

**Files:**
- Create: `hpcm_demo/ladder.py`
- Delete: `hpcm_demo/measure.py` (its race and tile logic moves here)
- Test: `tests/integration/test_demo_live.py` (rewritten)

**Interfaces:**
- Consumes:
  - Task 1's `photos.catalog`, `photos.check` and `reference.photo_ticks`;
  - `ResearchHpcmSession.encode_file`, `.decode(blob, backend=, synthesis=)` and `.model`;
  - `hpcm_bench.bitstream.unpack_bitstream` and `hpcm_bench.baseline.crop_image`;
  - `hpcm_parallel.scheduler.ParallelDecoder` and `decode_lockstep`; `hpcm_parallel.decoder.decode_batch` (B = 1, with `timeline`);
  - `hpcm_parallel.tiles.encode_tiled`, `decode_tiled` and `tile_grid`.
- Produces:
  - `RUNGS: list[tuple[str, str, str]]`, holding (id, label, file) in the fixed order.
  - `prepare_photo(session, dataset, stem, files_dir, progress) -> dict`:
    - encodes or reuses (after a digest check) the whole, t512 and t256 files;
    - preflights the whole file through `session.decode(blob, backend='upstream')` once;
    - calls `progress(label, state, ms)` per step;
    - returns `{"item", "blobs": {"whole", "t512", "t256"}, "files": {...bytes and tiles}, "original": Tensor}`.
  - `race(session, decoders: dict[int, ParallelDecoder], prepared, rungs: list[str], ticks: dict, progress, emit) -> tuple[dict, dict[str, bytes]]`:
    - runs each ticked rung (warm-up, then a timed decode, then the exactness check);
    - calls `emit(rung_result)` as each finishes;
    - runs the instrumented anatomy pass last, labelled in the data;
    - returns the race data and files per the format.
  - `kodak(session, decoders, files_dir, workers: list[int], ticks, progress, emit) -> tuple[dict, dict[str, bytes]]`.
  - `meta(session) -> dict`.
- Timed paths, per rung:
  - **`stock`:** `unpack_bitstream`, then `session.model.decompress(strings, shape)['x_hat']`, then `crop_image`, with no patch active. This is the same path as `scripts/evaluate_parallel_decoding.py`'s upstream control.
  - **`native`:** `session.decode(blob, backend='native-serial')`.
  - **`overlap`:** `session.decode(blob)`.
  - **`tiles512-1`, `tiles512-4`, `tiles256-4`:** `decode_tiled(decoders[k], blob)`.
  - **`fp16`:** `session.decode(blob, synthesis='fp16')`.
  - A rung that raises (including OOM) records `{"id", "error": "<Type>: <msg>"}`, and the race continues.

- [ ] **Step 1: Rewrite the integration test** on CLIC photo 0 (real photo, saved files), with one module-level session and decoders for 1 and 4 workers.
  - `test_race_all_rungs_on_real_clic_photo`:
    - 7 rung results;
    - `native` and `overlap` have `exact.equal` true;
    - `tiles512-4` and `tiles256-4` have `exact.equal` true;
    - `fp16` has `exact.against` null and `abs(psnr_db - overlap psnr_db) < 0.01`;
    - tile rungs have `len(tiles) == len(tile_grid(H, W, size))`;
    - every `ms > 0`;
    - anatomy has `whole` entries.
  - `test_prepare_reuses_saved_files`: a second `prepare_photo` encodes nothing (its progress shows "reused"), and the files' mtimes are unchanged.
  - `test_kodak_workers_identical`: `kodak(..., workers=[1, 4])` gives both runs with `identical == 24`.
- [ ] **Step 2: Run** `.venv/bin/python -m py_compile tests/integration/test_demo_live.py`. The GPU run waits for Task 5.
- [ ] **Step 3: Implement** `hpcm_demo/ladder.py` and delete `hpcm_demo/measure.py`.
  - Reuse `measure.py`'s helpers (`_ms`, `_pil`, `_bytes`), its warm-up rules (one warm-up per distinct shape, on the calling thread) and its seam crop logic.
  - The anatomy pass uses `decode_batch(session, [blob], timeline=tl)` for the whole image and `decode_tiled(decoders[4], blob, timeline=tl)` for `tiles512-4`.
- [ ] **Step 4: Run** `.venv/bin/python -m py_compile hpcm_demo/ladder.py`.
- [ ] **Step 5: Commit** `feat: add live decoder ladder measurements`.

### Task 3: Job API server and command

**Files:**
- Modify: `hpcm_demo/server.py` and `scripts/demo_live.py`
- Test: `tests/test_demo_server.py` (rewritten for jobs)

**Interfaces:**
- Consumes:
  - Task 1 (`photos`, `reference`, `recording` version 2);
  - Task 2 (`prepare_photo`, `race`, `kodak`, `meta`), live mode only.
- Produces:
  - the Job API table above;
  - `DemoState(session_dir, jobs: dict[str, Callable] | None, evidence, lock_path, page_dir)`, where `jobs` maps a kind to `fn(params, progress, emit) -> (kind, data, files, meta) | None` (prepare returns None) and is None in replay mode;
  - jobs run on one background thread under the in-process lock and `gpu_lock`. Progress and partial results are stored per job id and kept in memory.
  - `scripts/demo_live.py`: `[--replay DIR | --export DIR --out FILE] [--port N] [--no-browser] [--evidence FILE ...]`. Live mode does the following under `gpu_lock`:
    - creates the session directory, the session and `ParallelDecoder`s for 1, 2, 3 and 4 workers;
    - encodes the Kodak photos once;
    - releases the lock and serves.

- [ ] **Step 1: Write the failing tests** (CPU, with HTTP-boundary job fixtures only).
  - `test_job_lifecycle`: POST gives 202; polling shows `running`, then `done`, with steps and partial results.
  - `test_second_job_while_running_is_409`.
  - `test_gpu_lock_held_is_503_and_no_job`.
  - `test_bad_rung_or_photo_is_400`.
  - `test_replay_mode_jobs_404`.
  - `test_photos_and_thumbs`: real `catalog('clic')` length 41, and a thumbnail served as image/jpeg.
  - Keep the `/files` traversal, `%00` and broken-session tests.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_demo_server -v`. Expected: failures.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run Step 2's command, and `--help`.** Expected: OK.
- [ ] **Step 5: Commit** `feat: serve the decoder ladder as polled GPU jobs`.

### Task 4: Design system and the ladder page

**Files:**
- Create: `hpcm_demo/DESIGN.md`
- Rewrite: `hpcm_demo/page/index.html`, `app.js` and `style.css`

**Interfaces:**
- Consumes:
  - the Job API;
  - recording format version 2;
  - `/api/evidence` as `{"kodak", "tiles"}`;
  - in export mode, `window.DEMO = {"mode": "export", "session", "evidence"}`;
  - `index.html` keeps exactly `<link rel="stylesheet" href="style.css">` and `<script src="app.js"></script>`.

- [ ] **Step 1: Write `hpcm_demo/DESIGN.md`,** then mirror its tokens as CSS variables.
  - **Neutrals:** neutral scale roles (text, muted, line, surface, page).
  - **Accent:** one accent (race button, active rung, leader).
  - **Data colours:** a separate data palette for 4 phases (Okabe-Ito based).
  - **Type:** the system sans stack and a 6-step type scale; `tabular-nums` on every number.
  - **Spacing:** an 8 px scale.
  - **Shape:** radius 0-6 px, and no shadows or gradients.
  - **Icons:** one inline icon set (play, check, cross, spinner).
  - **States:** loading, busy, error, empty.
  - **Motion:** feedback only, honouring `prefers-reduced-motion`.
  - **Reference note:** "not based on real reference sites: UXKIN not connected, Mobbin needs a paid plan, Awwwards returned 403".
- [ ] **Step 2: Build the page per the spec's "What the page is"**, sections 1-4, top to bottom, no tabs.
  - **Headline:** specific, for example "How one HPCM photo is decoded, and each change that made it faster without changing a pixel".
  - **Picker:** a dataset switch plus a scrollable thumbnail grid. Prepare runs on pick, with a step loading state.
  - **Ladder:** rows with a checkbox, label, live bar, ms, an exactness mark and the reference tick.
  - **Race:** the button runs the ticked rungs with live bars from `partial`, then the side-by-side replay on a shared clock with the exact footer sentence.
  - **Photo panel:** the largest element. Whole rungs appear at their end time; tiles appear per `end_ms`. The seam zoom appears under the tile rungs' cost line.
  - **Section 2:** the anatomy timelines with the exact label, and one sentence per rung computed from this run's numbers.
  - **Section 3:** the Kodak live throughput, with a grid filling per worker count and ticks from `reference`.
  - **Section 4:** reference ticks inline only, plus the tile cost line (bytes, PSNR and BD-rate from `/api/evidence` when present).
- [ ] **Step 3: Verify (CPU only).**
  - Build a scratchpad-only preview version 2 session labelled "LAYOUT PREVIEW, not a measurement". Use real timings where any exist, for example the campaign's per-photo medians for CLIC photo 0. Never write it under `results/`.
  - Serve it with `scripts/demo_live.py --replay <dir> --no-browser --port 8790` once Task 3 has landed, or with a scratchpad static mimic before then.
  - Take Playwright screenshots at 1280x720 and 1920x1080 of: the picker loading state, a mid-race, the finished race, the anatomy, the Kodak section and an export.
  - Check: no horizontal scroll, no console errors, and the review focus items 4 and 5.
- [ ] **Step 4: Commit** `feat: rebuild the demo page as a live decoder ladder`.

### Task 5: Live GPU verification (after the campaign)

- [ ] **Step 1:** Under the GPU lock, run `.venv/bin/python -m unittest tests.integration.test_demo_live -v`. Expected: 3 OK.
- [ ] **Step 2:** Under the GPU lock, run `.venv/bin/python scripts/demo_live.py --no-browser --port 8791`, then drive three jobs with curl:
  - prepare and race all rungs on CLIC photo 0;
  - prepare and race all rungs on Tecnick photo 0;
  - kodak with workers [1, 2, 3, 4].

  Expected:
  - every exact rung equal;
  - Kodak identical 24 for every worker count;
  - reference ticks present for the CLIC and Tecnick rungs the campaign timed.
- [ ] **Step 3:** Take Playwright screenshots of the real session: the finished race, the anatomy, and Kodak.
- [ ] **Step 4:** Export the session. Expected: under 25 MB, and it plays served over http.
- [ ] **Step 5:** Record the paths and numbers in the ledger.
