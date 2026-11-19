# Parallel HPCM decoding: design

Status: approved for implementation, 2026-11-20. The user said "start implementing, focus on parallelization and speedup". The separate builder-check round was skipped so implementation could start as asked (controller's call).

## Why

This is a parallel computing class project. The goal is proof, from real tests, that better parallelization speeds up an already strong learned image decoder: HPCM with this repository's exact native decoder (`native-overlap`). The comparison must not be against a weak baseline. The work ends in a demo.

## What exists today

- **Decode structure.** One HPCM decode is a hyperprior step (z) and 11 latent steps (s1: 2, s2: 3, s3: 6), then terminal synthesis `g_s`. Each latent step works as follows:
  1. GPU prior networks compute table indices.
  2. The indices are copied to the host, which synchronizes the stream.
  3. Native CPU rANS decodes the symbols.
  4. The symbols return to the GPU.
- **Where time goes.** These are instrumented single runs, `docs/native-full-evidence.md`:

  | Photo | Total | Stage-3 prior | `g_s` | CPU entropy |
  | --- | ---: | ---: | ---: | ---: |
  | Kodak 01 | ≈167 ms | ≈57 ms | ≈73 ms | ≈4.5 ms |
  | 2048×1365 CLIC photo | ≈1341 ms | ≈549 ms | ≈578 ms | ≈14 ms |

- **Earlier parallel work** (`docs/overlap-evidence.md`, `docs/exact-gpu-evidence.md`, `docs/native-stage-evidence.md`):
  - CPU/GPU fusion overlap is ≈1.9% faster than stock HPCM, and ≈0.8% faster than the native serial decoder.
  - Prepared-table native rANS is 3.9× faster on entropy decoding alone, but only 4.2% faster end to end.
  - Four independent entropy streams give 2.1× on entropy decoding (eight streams are slower) and add 1.9–14.9% bits.
  - Single-image latency is bounded by the 12-step dependency chain and by GPU work. The remaining parallelism is **across images** (part 1) and **across independent image regions** (part 2).
- **One decode per process.** Native activation patches process-wide state: the `src.entropy_models.ubransDecoder` factory, model buffers, and the attention `forward` methods for fusion overlap. A lock in `hpcm_codec/session.py` rejects a second concurrent decode.
- **Native coder threading.** `native/stage_ans.cpp` releases the Python GIL while decoding, and has an OpenMP multi-stream path.
- **Device-bound exactness.** GPU-encoded HPCM files do not decode on the CPU: 0 of 48, including the exact decoder (`docs/selective-exactness-evidence.md`, cross-device section). Every parallel variant therefore runs on the GPU, and every variant is audited for exact output.
- **Concurrency headroom spike.** Separate processes give no throughput gain, but one decode leaves the GPU about 25% idle; see "Headroom spike" below.

## Goals

1. **Part 1: pipelined multi-image decoding.** Keep K images in flight on one GPU, for higher throughput (images/s) than one-at-a-time `native-overlap`, with bit-identical results for every image.
2. **Part 2: tile-parallel decoding.** Code a large photo as independent tiles and decode the tiles in parallel. This should lower single-photo latency, with its file-size and quality cost measured.
3. **Controls.** A multi-process control (naive parallelism) and a batched lock-step experiment (data parallelism, audited for exactness).
4. **Evidence.** Repeated real-image measurements, an Amdahl/critical-path analysis, and an evidence document.
5. **Demo.** One command on the laptop that shows the speedup live and opens a results page.

## Non-goals

- No model changes, retraining, or new compression method. The checkpoint stays fixed.
- No reduced-precision synthesis in the primary results. Stacking parallel decoding on top of TF32/FP16 `g_s` is an optional extra, labelled not bit-exact, done only if time allows.
- No multi-GPU work, no cross-device claims, and no Colab.
- The paused selective-exactness BD-rate/MS-SSIM matrix is not resumed. Only the rate/quality numbers the tiles need are measured.

## Anti-goals: failure even if it runs

- A speedup measured against a weak baseline, for example stock upstream HPCM, or a serial path slower than `native-overlap`.
- A parallel variant reported as exact that changes any symbol, table index, latent or pixel.
- Claims drawn from single, smoke or profiled runs, from synthetic images, or with failures dropped.
- A tile speedup reported without its compression cost.
- Demo numbers that disagree with the evidence. The live demo is illustrative; headline numbers come from the repeated measurements.

## Constraints

- `AGENTS.md`, in full:
  - Real photographs, real encode, saved files, reread, native decode.
  - Exact comparison of residual symbols, table indices, latents and reconstructions.
  - A fail-closed integration command.
  - Repeated measurements with same-session controls, rotating order, raw samples, and separate development and reporting splits.
  - The pinned upstream, the fixed public codec guard and historical results stay untouched.
- **Hardware.** One RTX 3070 Laptop GPU (8 GB) and a 16-thread CPU, with Python 3.10 and PyTorch 2.5.1/CUDA 12.4 (`.venv`). GPU jobs run one at a time.
- **User preference.** Tests and measurements run at milestones only, not after every step.

## Approaches

| # | Approach | Trade-off | Role (user's choice) |
| --- | --- | --- | --- |
| 1 | Threads plus CUDA streams, one shared model, a re-entrant per-image decoder | Most new code: the 12-step loop is rewritten and proven exact. Python's GIL may cap scaling. Shared weights save memory. | **Main engine** |
| 2 | K processes, each running today's decoder | Almost no new code, but K model copies, and processes time-slice the GPU (the spike measured 0.92–0.96× throughput) | **Naive-parallel control** |
| 3 | Batched lock-step: K equal-size images or tiles per network call, K entropy streams on parallel CPU threads | Best GPU efficiency and natural for tiles, but batch size may change GPU arithmetic and break exact indices | **Audited experiment**: timed only if exact, otherwise recorded as a negative result |

## Design

### A. Re-entrant decoder (new package `hpcm_parallel/`)

- `decoder.py` reproduces upstream `decompress` / `decompress_hpcm`, plus the fusion-overlap deferral, step for step. All of its state is per call:
  - its own native `stage_ans` decoder, built from tables prepared once by `NativeRuntime`;
  - no monkeypatching and no process lock.
- The model is shared and read-only (`eval`, `inference_mode`). It is loaded through `ResearchHpcmSession`, so the checkpoint digest is verified.
- All of a job's GPU work goes on the job's CUDA stream. Host copies synchronize only that stream (events), never the whole device.
- Every decode can record phase timestamps for timelines: prior issue, host wait, rANS, and `g_s`.
- **Exactness gate.** With one worker, the new decoder must reproduce today's `native-overlap` decode exactly on all 24 Kodak saved files: symbols, indices, latents and reconstruction. The same check then runs with K workers.

### B. Scheduler (part 1)

- `ParallelDecoder(session, workers=K)` runs K worker threads. Each worker owns a CUDA stream and decodes whole images from a shared queue. Results come back in input order, with each image's latency and phase timeline.
- The overlap emerges from the concurrency: one image's `g_s` (heavy GPU work) overlaps other images' entropy steps (CPU work plus small kernels).
- K is capped by GPU memory. The default is chosen from measurement, likely at most 4 for Kodak.
- If profiling shows contention, the builder may add a two-stage pipeline variant: entropy workers hand latents to a dedicated synthesis stream.
- **Failures.** A job that raises fails only that job, with its error. Other jobs complete or are cancelled cleanly; nothing hangs, and partial output is never reported as success.

### C. Tiled codec (part 2)

- **New tiled container:**
  - a header with magic, version, image size, tile size, grid and checkpoint digest;
  - a bounds-checked tile directory of offsets and lengths;
  - payload tiles, each a standard HPCM container from the existing encoder applied to that tile's crop.
  - Damaged or truncated files, and files for the wrong checkpoint, are rejected before any decoding.
- **Tile sizes 512 and 256** (multiples of 64), compared with the whole image. Edge tiles take the remainder. *(My call.)*
- **Decoding.** Tiles are jobs for the same `ParallelDecoder`. They are stitched together and cropped back to the original size.
- **Datasets.** Full CLIC (41 photos) and full Tecnick (100), at native resolution. Kodak is too small to tile usefully. *(My call.)*
- **Measured:**
  - Latency of the whole-image decode (exact, unchanged file) against tiled decoding with K = 1, 2, 4 workers. This gives strong-scaling curves per tile size.
  - Complete tiled-file size and PSNR against the whole image, at all six released Base MSE rates. This gives an RD curve and a BD-rate over the common quality interval only: never extrapolated, and undefined when the curves are nonmonotone or disjoint.
  - Peak GPU memory.

### D. Controls and variants measured in the same session

- **Part 1:**
  - upstream HPCM (reference only);
  - `native-overlap` one at a time (**baseline**);
  - parallel decoder with K = 1, 2, 3, 4;
  - K-process control;
  - batched lock-step (audited first, timed only if exact).
- **Part 2:** whole-image `native-overlap`, tiled with K = 1, and tiled with K > 1.

### E. Measurement protocol (milestone runs)

- Real saved files. An exact audit runs before any timing. Variant order rotates.
- At least three fresh processes for every reported number, raw samples kept, medians reported with the range across processes.
- Development and reporting splits are reported separately: Kodak 01–06 versus the rest, and the CLIC labels as recorded.
- **Throughput** is images divided by the wall span of a full manifest pass. **Latency** distributions (p50/p90) are always reported next to throughput, because pipelining trades latency for throughput.
- **Amdahl analysis.** The serial fraction per image is computed from the phase timelines, and the predicted scaling is compared with the measured scaling.

### F. Demo

`scripts/demo_parallel.py` runs as one command, in about 2 minutes, on the laptop:

1. **Throughput race.** The 24 Kodak files are decoded one at a time, then with K workers, with live progress, images/s, and an exactness check shown on screen.
2. **Tile mosaic.** One large CLIC photo is decoded whole, then tiled with parallel workers; tiles appear as they finish.
3. **Results page.** It writes `results/demo-<timestamp>/index.html`, containing:
   - a CPU/GPU timeline (Gantt) for the serial and parallel runs;
   - throughput and scaling charts;
   - the tile mosaic with seam close-ups;
   - the headline numbers, taken from the repeated-measurement reports and clearly separated from the live run.

The static page can later be published to share with the class.

### G. Tests (milestones only)

- **M1, decoder:** an integration test that the re-entrant decoder is exact against `native-overlap` on all 24 Kodak saved files at K = 1 and K = 4. Fault injection during a real parallel decode checks that one failing job neither hangs nor corrupts the others.
- **M2, tiles:**
  - an integration round trip on real CLIC and Tecnick photos: encode, save, read, decode, with per-tile evidence exactly equal to the encoder's;
  - rejection of a damaged directory, truncation, and the wrong checkpoint;
  - unit tests for tile-geometry edge cases and for the BD-rate boundary cases.
- **M3, evaluation:** the repeated measurements described in E.
- The integration command fails, never skips, on missing data, CUDA, checkpoint or native coder.

### Code layout *(my call)*

- `hpcm_parallel/decoder.py`, `scheduler.py`, `tiles.py`, `analysis.py`
- `scripts/evaluate_parallel_decoding.py`, `scripts/evaluate_tiled_decoding.py`, `scripts/demo_parallel.py`
- `tests/integration/test_parallel_decoder.py`, `tests/integration/test_tiled_codec.py`, `tests/test_tiles.py`
- `docs/parallel-decoding-evidence.md`

## Headroom spike (throwaway, development only)

`results/spike-concurrency-20261120` ran 1–4 separate processes, each running today's exact `native-overlap` decoder over the 24 Kodak saved files: three passes, two rounds in rotating order. Every output was exact.

| Processes | Images/s (round 1 / round 2) | vs 1 process | Median latency | GPU busy (nvidia-smi) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.21 / 5.91 | 1.00× | 162 / 170 ms | 76 / 74% |
| 2 | 5.83 / 5.69 | 0.94 / 0.96× | 342 / 352 ms | 89% |
| 3 | 5.78 / 5.70 | 0.93 / 0.96× | 520 / 525 ms | 91 / 92% |
| 4 | 5.72 / 5.70 | 0.92 / 0.96× | 698 / 701 ms | 93% |

What this shows:
- Separate processes time-slice the GPU, so the naive control loses throughput and its latency grows linearly.
- One decode leaves the GPU idle about a quarter of the time (host synchronizations, CPU rANS, Python dispatch), and many prior-network kernels are small. That is the room the single-process engine targets:
  - fill idle gaps with other streams' work, bounded near 1.3× if kernels keep their speed;
  - run small kernels side by side or batched.
- Batching is the largest potential lever. Whether it keeps exact indices decides whether it counts.

This is a development probe, not a performance claim.

## Left to the builder

- Placement of streams and events.
- Pinned host buffers and cross-stream allocator safety.
- The default K.
- Whether to add the two-stage pipeline variant.
- The styling of the demo page.
