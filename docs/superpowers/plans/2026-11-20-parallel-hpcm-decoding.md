# Parallel HPCM Decoding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove, with repeated real-image measurements, that parallel decoding speeds up HPCM beyond the strongest existing exact decoder, and show it in a one-command demo.

**Architecture:** There are three layers:
1. **`hpcm_parallel.decoder.decode_batch`:** a lock-free rewrite of upstream `decompress` that keeps all state per call. It decodes B same-shape files in lock-step, and B=1 is exactly today's `native-overlap` decode.
2. **`hpcm_parallel.scheduler.ParallelDecoder`:** runs `decode_batch` in K worker threads, each on its own CUDA stream.
3. **`hpcm_parallel.tiles`:** codes large photos as independent tiles that become jobs for the same engine.

The evaluation scripts measure throughput (Kodak) and tile latency and rate cost (CLIC, Tecnick) against same-session controls. A demo script turns the evidence into a results page.

**Tech Stack:** Python 3.10, PyTorch 2.5.1 + CUDA 12.4 (`.venv`), the native `stage_ans` rANS extension (releases the GIL), and the stdlib `threading`, `queue` and `concurrent.futures`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-20-parallel-hpcm-decoding-design.md`

## Global Constraints

- **`AGENTS.md` binds every task.** Real photographs, real encode, saved files, reread, native decode, and exact comparison of residual symbols, table indices, latents and reconstructions. Random or generated images, fabricated decoder outputs and empty assertions do not count.
- **Exactness** means `hpcm_bench.validation.assert_evidence(reference, actual)` passes. The reference is `ResearchHpcmSession('hpcm-base-mse-0.0067').decode(blob, audit=True)`, the `native-overlap` default.
- **The baseline for every speedup** is `native-overlap` decoding one image at a time through that session, measured in the same process session.
- **Never modify** `third_party/lic-hpcm/`, `hpcm_codec/`, `hpcm_bench/`, `hpcm_research/`, the checkpoints, or any existing `results/` directory. New results go to new directories, and scripts refuse to overwrite.
- **Datasets.** Part 1 uses `docs/kodak-manifest.json` (24 photos; split field: development = IDs 1–6). Part 2 uses `docs/clic2020-native-manifest.json` (41) and `data/tecnick-research/manifest.json` (100), at native resolution, never resized.
- **Tile sizes** are 512 and 256. Timing uses `hpcm-base-mse-0.0067`; rate and quality use all six `hpcm-base-mse-*` rates.
- **The GPU is one RTX 3070 Laptop (8 GB).** Run one GPU job at a time.
- **Tests at milestones.** While iterating, run only the task's focused test. The full integration command `.venv/bin/python -m unittest discover -s tests/integration -v` runs at M1 (end of Task 2), M2 (end of Task 4) and M3 (Task 7). It must fail, never skip, on missing data, CUDA, checkpoint or native coder.
- **Measurements:**
  - an exact audit before any timing;
  - rotating variant order;
  - raw samples kept;
  - medians with the range across at least 3 fresh processes for reported numbers;
  - development and reporting splits reported separately;
  - throughput always reported together with p50/p90 latency.
- **Commits** use `git -c user.name=swl -c user.email=garvit673@gmail.com commit`. The message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push.

## Review Focus

1. **Mixed orientations in flight.** Kodak mixes 768×512 and 512×768. Threads must decode both correctly. Lock-step batching must never mix shapes; it raises `ValueError`. *(Task 1 and Task 2 tests.)*
2. **One failing job among many.** A truncated stream or an injected out-of-memory error inside one job must fail only that job, with its error recorded. The others finish exactly, and nothing hangs. *(Task 2 test.)*
3. **Mixing with the session decoder.** Calling `decode_batch` while a `session.decode` patch is active on the same model must raise `RuntimeError`, not silently decode through patched methods. *(Task 1 test.)*
4. **Hostile or mismatched tiled files.** Truncation, a tile-count mismatch, lengths that overflow the file, or a tile from another checkpoint must be rejected with `ValueError` before any decoding. *(Task 4 test.)*
5. **Awkward geometry.** A photo smaller than one tile, dimensions not divisible by the tile size, and 1-pixel edge strips must all stitch back to the exact original size. *(Task 4 unit test.)*

---

### Task 1: Re-entrant batch decoder

**Files:**
- Create: `hpcm_parallel/__init__.py` (empty) and `hpcm_parallel/decoder.py`
- Test: `tests/integration/test_parallel_decoder.py`

**Interfaces:**
- Consumes:
  - `ResearchHpcmSession` (`hpcm_research/session.py`): `.model`, `.runtime` (`NativeRuntime`: `.backend.Decoder(payload)`, `.tables[signature] -> (CdfTable, max_calls)`, `.buffers[name]`), `.checkpoint_sha256`, `.encode_file(src, dst)` and `.decode(blob, audit=True)`;
  - `hpcm_bench.bitstream.unpack_bitstream(blob, sha) -> {'strings': [main, hyper], 'shape', 'original_hw', 'padded_hw'}`;
  - `hpcm_bench.baseline.crop_image`.
- Produces: `decode_batch(session, blobs: list[bytes], *, audit: bool = False, timeline: list | None = None) -> list[dict]`. It returns one dict per blob, in order:
  - `'image'`: a cropped `[1,3,h,w]` CUDA float tensor, identical to `session.decode(blob).image`;
  - `'evidence'`: `{'steps': 12 × (symbols, indexes) int CPU vectors, 'latents', 'reconstruction'}` in exactly the format of `hpcm_bench.validation.decode_evidence`, or `None`.
  
  `timeline`, when given, receives `(phase, item, start_ns, end_ns)` tuples from `time.monotonic_ns()`. The phases are `'hyper'`, `'prior'`, `'rans'` and `'synthesis'`.

- [ ] **Step 1: Write the failing tests.** In `test_parallel_decoder.py`, set up `ResearchHpcmSession('hpcm-base-mse-0.0067')` once and encode all 24 Kodak photographs with `encode_file` into a temp dir. Read the bytes back. The tests:
  - `test_single_item_matches_native_overlap_on_full_kodak`: for every file, `assert_evidence(session.decode(blob, audit=True).evidence, decode_batch(session, [blob], audit=True)[0]['evidence'])`, and the images are `torch.equal`.
  - `test_rejects_mixed_shapes`: a portrait and a landscape Kodak blob in one call raise `ValueError`.
  - `test_refuses_while_session_patch_active`: inside `hpcm_bench.variants.decoder_variant(session.model, 'fusion-overlap')`, `decode_batch` raises `RuntimeError`.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.integration.test_parallel_decoder -v`. Expected: an ImportError for `hpcm_parallel`.
- [ ] **Step 3: Implement `decode_batch` in `hpcm_parallel/decoder.py`.**
  - Mirror upstream `HPCM_Base.decompress` and `decompress_hpcm` (`third_party/lic-hpcm/src/models/HPCM_Base.py:422-445, 460-561`) step for step. Call the model's own submodules and helpers (`build_indexes_z`, `h_s`, `get_mask_*`, `get_s1_s2_with_mask`, `combine_for_writing_s*`, `build_indexes_conditional`, `recon_for_s2_s3`, the priors, `attn_s*`, `context_net`, `g_s`). Never patch the model or modules.
  - **Fusion-overlap order inside each latent step** (this is what `native-overlap` does in `hpcm_bench/variants.py`): compute `indexes_r`, copy it to the host (`.cpu()` synchronizes only the current stream), then launch `attn_s*`, then run CPU rANS, then copy the symbols back to the device.
  - **Each item has its own** `runtime.backend.Decoder(main)` and `Decoder(hyper)`. Tables come from `runtime.tables`, keyed by the shapes of `runtime.buffers` `quantized_cdf_{y,z}`, `cdf_length_{y,z}` and `offset_{y,z}`. Enforce the `max_calls` / `finished()` checks exactly as `native_backend.Adapter` does.
  - **For B > 1**, split each step's host indices per item (`indexes_r[b].reshape(-1)`) and decode the B slices concurrently with a `ThreadPoolExecutor(max_workers=B)`; the native decoder releases the GIL. Then stack the results.
  - **Raise `RuntimeError`** if `'_hpcm_execution_variant' in model.__dict__` or `'_hpcm_native_backend' in sys.modules['src.entropy_models'].__dict__`. Raise `ValueError` if the padded shapes differ.
- [ ] **Step 4: Run Step 2's command.** Expected: 3 tests OK.
- [ ] **Step 5: Commit** with the message `feat: add re-entrant batch decoder for parallel HPCM decoding`.

### Task 2: Multi-stream scheduler and lock-step mode (milestone M1)

**Files:**
- Create: `hpcm_parallel/scheduler.py`
- Test: append to `tests/integration/test_parallel_decoder.py`

**Interfaces:**
- Consumes: Task 1 `decode_batch`.
- Produces:
  - `ParallelDecoder(session, workers: int)` is a context manager. It owns `workers` persistent threads, each with its own `torch.cuda.Stream()`, and runs `decode_batch(session, [blob], ...)` under `torch.inference_mode()` and that stream.
    - `.decode_all(blobs: list[bytes], *, audit=False, timeline=None) -> list[dict]` returns results in input order. Each result is the `decode_batch` item plus `'error': str | None`, `'worker': int`, `'start_ns'` and `'end_ns'`.
    - A job's exception becomes that job's `'error'` (with `'image'` set to `None`); other jobs continue.
    - Each result is synchronized on its own stream before being returned.
  - `decode_lockstep(session, blobs, batch: int, *, audit=False, timeline=None) -> list[dict]` groups consecutive same-padded-shape blobs into chunks of at most `batch`. Each chunk is one `decode_batch` call, and results come back in input order.

- [ ] **Step 1: Write the failing tests:**
  - `test_four_workers_exact_on_full_kodak`: `ParallelDecoder(session, 4).decode_all(all 24 blobs, audit=True)`. Every item passes `assert_evidence` against the single-session reference, and the order matches the input order. Mixed orientations are included.
  - `test_failed_job_does_not_stop_others`:
    - Job 5 is a real Kodak stream whose main payload is truncated by 64 bytes and repacked with `pack_bitstream`, so the container is valid but the native coder fails mid-decode.
    - Job 9 wraps `g_s` for that call only so that it raises `torch.cuda.OutOfMemoryError`. This is deliberate fault injection during a real decode.
    - Both jobs report non-empty `'error'`; the other 22 are exact. The whole call finishes within 120 s.
  - `test_lockstep_groups_by_shape`: `decode_lockstep(session, blobs, 4)` returns 24 results in order. Do not assert exactness here; batching exactness is an audited experiment (Task 3).
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.integration.test_parallel_decoder -v`. Expected: the new tests fail with an ImportError.
- [ ] **Step 3: Implement `ParallelDecoder` and `decode_lockstep` in `hpcm_parallel/scheduler.py`** with the stdlib `threading` and `queue`. Workers exit on `close()` / `__exit__`. Model weights stay shared and read-only.
- [ ] **Step 4: Run Step 2's command.** Expected: all tests in the file OK.
- [ ] **Step 5: Milestone M1.** Run the full integration command from Global Constraints. Expected: OK, no skips.
- [ ] **Step 6: Commit** with the message `feat: add multi-stream parallel decoder and lock-step batching`.

### Task 3: Part 1 throughput evaluation

**Files:**
- Create: `scripts/evaluate_parallel_decoding.py`

**Interfaces:**
- Consumes: Task 2's `ParallelDecoder` and `decode_lockstep`, and `ResearchHpcmSession`.
- Produces:
  - **`report.json`** in a new `--output` directory, containing:
    - `variants` → split → `{throughput_img_s, latency_p50_ms, latency_p90_ms, samples: [...]}`;
    - `lockstep_audit` → K → `{exact: bool, first_difference}`;
    - `timeline` → variant → a list of `(phase, item, start_ns, end_ns, worker)`;
    - `phase_breakdown_ms`;
    - provenance.
  - **The `--control-worker` mode,** used internally for the multi-process control.

- [ ] **Step 1: Implement** following the provenance, guard and immutability pattern of `scripts/evaluate_selective_exactness.py`: `verify_working`, manifest and source hashes, final guards.
  - Encode the full Kodak manifest with `encode_file` into `output/files`, then reread the files.
  - **Variants:**
    - `serial-session`: `session.decode` one at a time (the baseline);
    - `engine-1`;
    - `threads-2`, `threads-3`, `threads-4`;
    - `lockstep-2` and `lockstep-4`, each audited against the reference first with `assert_evidence` and timed only if exact, otherwise recorded as invalid;
    - `processes-2` and `processes-4` (the naive control): K child processes of this script in `--control-worker` mode, synchronized by ready and go files, as in the spike at `/tmp/claude-1000/-home-swl-projects-image-decompression-proj/466d1453-c13e-4041-b046-308b4a910372/scratchpad/spike-concurrency/` (the spike scripts are a reference only).
  - **Throughput** = images / wall span of one pass over a split. Run the development and reporting splits as separate passes.
  - Run 2 warm-up passes, then `--rounds` (default 3) rounds with rotating variant order, 3 passes per variant per round. Every output is checked with `torch.equal` against the reference after its timer.
  - Record one timeline per variant from an extra untimed pass.
- [ ] **Step 2: Development check.** Run `.venv/bin/python scripts/evaluate_parallel_decoding.py --output results/parallel-kodak-dev-check-20261120 --rounds 1`. Expected: exit 0, with a `report.json` whose `threads-*` reconstructions are all exact. This is a development check, not evidence; record its throughput numbers in the commit message as such.
- [ ] **Step 3: Commit** with the message `feat: evaluate multi-image parallel decoding throughput`.

### Task 4: Tiled codec (milestone M2)

**Files:**
- Create: `hpcm_parallel/tiles.py`
- Test: `tests/integration/test_tiled_codec.py` and `tests/test_tiles.py`

**Interfaces:**
- Consumes: Task 2's `ParallelDecoder` and `decode_lockstep`; `hpcm_bench.baseline.pad_image`; `hpcm_bench.bitstream.pack_bitstream` and `unpack_bitstream`; `hpcm_codec.session._operation`, the same lock `encode_file` holds.
- Produces:
  - `tile_grid(height: int, width: int, tile: int) -> list[tuple[int, int, int, int]]`: `(top, left, h, w)` in row-major order, with edge tiles taking the remainder;
  - `encode_tiled(session, image: Tensor[1,3,H,W] in [0,1], tile: int) -> bytes`;
  - `unpack_tiled(blob: bytes, checkpoint_sha256) -> {'height', 'width', 'tile', 'tiles': list[bytes]}`;
  - `decode_tiled(decoder: ParallelDecoder, blob: bytes, *, lockstep: int = 0, audit=False, timeline=None) -> {'image': Tensor[1,3,H,W], 'tiles': list[dict]}`. `lockstep > 0` uses `decode_lockstep` with that batch size.
  - **Container:** `MAGIC = b'HPCMT001'`, then the big-endian uint32 values H, W, tile and n, then n uint64 lengths, then the n concatenated standard HPCM containers. Each tile is encoded exactly as `encode_file` does: `pad_image`, then `model.compress`, then `pack_bitstream` on the tile crop.

- [ ] **Step 1: Write the failing tests:**
  - **`tests/test_tiles.py` (CPU only):** `tile_grid` covers every pixel exactly once for (1365, 2048, 512), (1200, 1200, 256), (300, 200, 512) (a single tile), (513, 257, 256) (1-pixel strips) and (2048, 1365, 256). `unpack_tiled` raises `ValueError` on:
    - bad magic;
    - truncation;
    - n ≠ `len(tile_grid(...))`;
    - lengths that sum past the end of the file.
    
    These container cases are built from small byte strings by hand. They test parsing only.
  - **`tests/integration/test_tiled_codec.py`:** on 2 CLIC and 2 Tecnick photographs (the first two of each manifest), at native resolution, with tile sizes 512 and 256:
    - `encode_tiled` → save → reread.
    - `decode_tiled` with `ParallelDecoder(session, 4)` and audit on: every tile's evidence passes `assert_evidence` against `session.decode(tile_blob, audit=True)`.
    - The stitched image equals the per-tile references stitched together, and has the original shape.
    - The `lockstep=4` output is compared and its exactness recorded, not asserted.
    - A file whose tile was encoded with `hpcm-base-mse-0.0035` is rejected by a 0.0067 session with `ValueError` before any decoding.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_tiles tests.integration.test_tiled_codec -v`. Expected: ImportError.
- [ ] **Step 3: Implement `hpcm_parallel/tiles.py`.**
- [ ] **Step 4: Run Step 2's command.** Expected: OK.
- [ ] **Step 5: Milestone M2.** Run the full integration command. Expected: OK, no skips.
- [ ] **Step 6: Commit** with the message `feat: add tile-parallel HPCM codec`.

### Task 5: BD-rate and tile evaluation

**Files:**
- Create: `hpcm_parallel/analysis.py` and `scripts/evaluate_tiled_decoding.py`
- Test: `tests/test_bd_rate.py`

**Interfaces:**
- Consumes: Task 4 `encode_tiled` / `decode_tiled`, and Task 2 `ParallelDecoder`.
- Produces:
  - `bd_rate(anchor: list[tuple[float, float]], test: list[tuple[float, float]]) -> dict` over `(bpp, psnr)` points. It returns `{'bd_rate_percent': float}` or `{'undefined': reason}`. It uses the classic Bjøntegaard method: a cubic `numpy.polyfit` of log10(rate) against PSNR, integrated over the common PSNR interval only. It is undefined if either curve has fewer than 4 points, is not strictly increasing in both rate and PSNR, or if the common interval is empty.
  - The `--output` directory holds `report.json` with, per dataset:
    - latency per variant (`whole`, `tiled-1`, `tiled-2`, `tiled-4`, `lockstep-4` if exact), per tile size;
    - an RD table per rate (whole and tiled bpp, PSNR);
    - BD-rate (tiled vs whole), computed on mean-per-rate curves;
    - peak GPU memory;
    - failure records.

- [ ] **Step 1: Write the failing tests** in `tests/test_bd_rate.py`:
  - identical curves → `0.0`, within 1e-9;
  - a test curve with rates exactly 0.9× the anchor's at the same PSNRs → `-10.0`, within 1e-6;
  - the same shifted curve restricted to the upper 4 of 6 PSNR points (a partial overlap) → still `-10.0`, within 1e-6;
  - disjoint PSNR ranges → `'undefined'`;
  - a non-monotone curve → `'undefined'`;
  - 3 points → `'undefined'`.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_bd_rate -v`. Expected: ImportError.
- [ ] **Step 3: Implement `bd_rate`.**
- [ ] **Step 4: Run Step 2's command.** Expected: OK.
- [ ] **Step 5: Implement `scripts/evaluate_tiled_decoding.py`** with the same guard pattern as Task 3, and `--dataset clic|tecnick`.
  - **Timing** at λ 0.0067: `whole` is `session.decode` of the whole-image file (the baseline). It is followed by tiled K=1, 2 and 4, and `lockstep-4` (audited first). Use 3 warm-ups and 10 samples per variant, in rotating order.
  - **RD:** encode whole and tiled at all six Base MSE rates; record bpp from complete file bytes, and PSNR against the source.
  - **Out-of-memory** on any photo or variant becomes a failure record. The report says the set is incomplete; photos are never resized.
- [ ] **Step 6: Development check.** Run it on `--dataset tecnick --limit 3 --output results/tiled-tecnick-dev-check-20261120`. Expected: exit 0. `--limit` is development-only and is recorded in the report.
- [ ] **Step 7: Commit** with the message `feat: evaluate tile-parallel decoding latency and rate cost`.

### Task 6: Demo

**Files:**
- Create: `scripts/demo_parallel.py`

**Interfaces:**
- Consumes: Tasks 2 and 4; optional `--evidence` paths to the Task 7 aggregate JSON files.
- Produces: a new `results/demo-<timestamp>/` directory containing `index.html`, PNGs and `demo.json`.

- [ ] **Step 1: Implement one command, `.venv/bin/python scripts/demo_parallel.py [--evidence results/parallel-decoding-aggregate.json results/tiled-decoding-aggregate.json]`.** It runs in about 3 minutes or less:
  1. **Throughput race.** Encode the 24 Kodak photographs to saved files. Decode them serially with `session.decode`, then with `ParallelDecoder(session, 4)`. Print live progress, images/s and the speedup, plus an exactness line (all 24 outputs `torch.equal` to the serial ones).
  2. **Tile mosaic.** Take the first CLIC photograph: decode it whole, then `encode_tiled(..., 512)` and `decode_tiled` with 4 workers. Save the whole and tiled PNGs, plus one seam close-up.
  3. **Results page.** Write `index.html` with:
     - an inline SVG Gantt timeline (serial against 4 workers) from the recorded timelines;
     - the live numbers;
     - the mosaic images;
     - the `--evidence` headline numbers, in a separate, clearly labelled "Repeated measurements" section (that section is omitted if `--evidence` is not given).
     
     Use matplotlib only if it imports in `.venv`; otherwise draw inline SVG. Never install into `.venv`.
- [ ] **Step 2: Run it once and open `index.html`.** Expected: exit 0, an exactness line reading "24/24 identical", and the page renders the timeline and the mosaic.
- [ ] **Step 3: Commit** with the message `feat: add parallel decoding demo`.

### Task 7: Repeated measurements, evidence and final check (milestone M3)

**Files:**
- Create: `scripts/aggregate_parallel_results.py` and `docs/parallel-decoding-evidence.md`

**Interfaces:**
- Consumes: the report formats from Tasks 3 and 5.
- Produces: `results/parallel-decoding-aggregate.json` and `results/tiled-decoding-aggregate.json`. They hold per-variant medians and ranges across processes, per split, plus BD-rate per dataset and tile size. They are new files, refused if already present.

- [ ] **Step 1: Run three fresh processes each, one at a time:**
  - `evaluate_parallel_decoding.py`: `results/parallel-kodak-20261120-s1..s3`.
  - `evaluate_tiled_decoding.py` for CLIC and for Tecnick: `results/tiled-{clic,tecnick}-20261120-s1..s3`.
  
  Keep every log. Mark a failed or aborted run with `aborted.json`; never delete it.
- [ ] **Step 2: Implement the aggregator and run it.** For each variant it reports the median, with the range across processes, of each process's throughput (or of its per-photo median latency), against `serial-session` / `whole`. It never pools samples across processes.
- [ ] **Step 3: Write `docs/parallel-decoding-evidence.md`:**
  - the headline speedups, with ranges;
  - p50/p90 latency;
  - the lock-step exactness verdicts;
  - the naive multi-process control;
  - tile strong scaling and BD-rate;
  - an Amdahl section: the per-image phase breakdown from the timelines, the predicted bound, and the measured scaling;
  - the limits: one GPU, one checkpoint for timing, and that the development photos have been seen before.
- [ ] **Step 4: Rerun the demo** with `--evidence` pointing at both aggregates.
- [ ] **Step 5: Milestone M3.** Run the full integration command plus `.venv/bin/python -m unittest discover -s tests -v`. Expected: both OK, no skips.
- [ ] **Step 6: Commit** with the message `docs: record parallel decoding evidence`.
