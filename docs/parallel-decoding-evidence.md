# Parallel HPCM decoding: evidence

Status: final, 2026-11-29. Both campaigns are complete: multi-image decoding on Kodak (part 1), and tile-parallel decoding on CLIC and Tecnick (part 2).

**The short answer** (details and costs in section 8):
- **Throughput:** 4 decoding threads raise Kodak throughput 1.240x [1.239, 1.245] over the strong exact baseline, with identical output. Single-photo latency does not improve.
- **Single-photo latency:** 512 px tiles decoded by 4 workers cut large-photo latency 1.294x on CLIC and 1.199x on Tecnick. The cost is a BD-rate of +3.2% and +4.3% and a visible tile seam.
- **What did not pay:** 256 px tiles, lock-step batching and separate processes.

## Question and setup

The question: can parallel decoding make an already strong, exact learned-image decoder faster on one laptop GPU?

The baseline is `serial-session`. It is this repository's exact native decoder with CPU/GPU fusion overlap (`native-overlap`), decoding one image at a time. It is the only denominator for every multi-image speedup. Part 2's tile setup is in section 5.

**Hardware and model**
- One NVIDIA GeForce RTX 3070 Laptop GPU (8 GB), an Intel i7-11800H, driver 620.70.06 and Python 3.10.22 (the `identity` field of each report). PyTorch 2.5.1 with CUDA 12.4 (the design spec).
- One fixed checkpoint for timing, `hpcm-base-mse-0.0067`, sha256 `72ebae1ad25bc895...` (`checkpoint_sha256`, identical in every report).

**Workload (part 1)**
- The full Kodak manifest (`docs/kodak-manifest.json`): 24 photos at 768x512, six of them portrait (Kodak 04, 09, 10, 17, 18, 19).
- Development split: Kodak 01-06. Reporting split: Kodak 07-24.
- Every run does a real encode, saves the `.hpcm` files, reads them back and decodes them.

**Variants**

| Variant | What it runs |
| --- | --- |
| `serial-session` | Baseline: native-overlap through the session, one image at a time |
| `upstream-serial` | Control: stock upstream HPCM `model.decompress`, one image at a time |
| `native-serial` | Control: native rANS without fusion overlap, one image at a time |
| `engine-1` | The new re-entrant decoder (`hpcm_parallel/`) with one worker thread |
| `threads-K` (K = 2, 3, 4) | K worker threads, each on its own CUDA stream, sharing one read-only model: K images in flight |
| `lockstep-K` (K = 2, 4) | Chunks of up to K consecutive same-shape images decoded together. The prior networks are batched, the K rANS streams decode on parallel CPU threads, and `h_s` and `g_s` run per image |
| `processes-K` (K = 2, 4) | Naive control: K separate processes, each with its own model copy and a round-robin share of the images |

**Protocol** (`scripts/evaluate_parallel_decoding.py`, one fresh process per run)
- An exact audit runs before any timing. Every variant then gets 2 warm-up passes over all 24 photos.
- Timing uses 11 rounds, with the variant order shifted every round (a cyclic Latin square). Each visit times 3 passes of each split. That gives 33 timed passes per variant, split and process.
- In this cyclic square each variant always has the same predecessor (`serial-session` follows `processes-4` in 10 of 11 rounds). The carry-over costs `serial-session` 0.42-0.53% on its first development pass (median over rounds of the first pass against the median of the other two passes in the same round, per session), and about 0% on the reporting split (-0.08 to 0.02%). The 33-pass development median moves by at most 0.11% against the median of its other 22 passes.
- One extra untimed pass per variant, over all 24 photos, records the phase timeline.
- Three fresh processes ran one after another: `results/parallel-kodak-20261127-s1`, `-s2` and `-s3`, each with `report.json` and a log beside it.

**Statistics** (runner metadata `timing`, then `scripts/aggregate_parallel_results.py`)
- *Throughput* of one pass is the images in the pass divided by its wall span, with CUDA synchronized. A process's throughput is the median of its 33 passes.
- *Speedup* is the variant's throughput divided by `serial-session`'s, in the same process and split.
- *p50 and p90 latency* are percentiles over every per-image latency from the process's 33 timed passes.
- Each reported value is the median [min, max] of the three per-process values. Samples are never pooled across processes.

## 1. Headline: Kodak throughput and latency

Source: `results/parallel-decoding-aggregate-20261127.json`, built by `scripts/aggregate_parallel_results.py` from the three Kodak reports.

### Reporting split (Kodak 07-24, 18 photos)

| Variant | Throughput (img/s) | Speedup vs serial-session | p50 latency (ms) | p90 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `serial-session` | 6.117 [6.113, 6.121] | 1.000 [1.000, 1.000] | 165.8 [165.6, 165.8] | 167.6 [167.4, 168.3] |
| `upstream-serial` | 5.836 [5.815, 5.844] | 0.954 [0.950, 0.956] | 173.8 [173.5, 173.8] | 175.7 [175.5, 176.4] |
| `native-serial` | 6.066 [6.055, 6.074] | 0.992 [0.989, 0.994] | 167.1 [167.0, 167.2] | 169.5 [169.2, 169.9] |
| `engine-1` | 6.133 [6.130, 6.136] | 1.003 [1.002, 1.003] | 165.2 [165.1, 165.4] | 167.1 [167.0, 167.6] |
| `threads-2` | 7.171 [7.157, 7.171] | 1.172 [1.170, 1.173] | 280.0 [279.8, 280.8] | 288.7 [288.5, 288.9] |
| `threads-3` | 7.461 [7.441, 7.465] | 1.219 [1.216, 1.221] | 394.1 [391.6, 394.5] | 420.5 [419.8, 425.7] |
| `threads-4` | 7.589 [7.580, 7.608] | 1.240 [1.239, 1.245] | 500.2 [499.3, 501.8] | 605.9 [602.1, 614.6] |
| `lockstep-2` | 6.445 [6.433, 6.449] | 1.053 [1.052, 1.055] | 311.9 [311.6, 312.6] | 314.6 [314.5, 314.9] |
| `lockstep-4` | 6.352 [6.340, 6.356] | 1.038 [1.036, 1.040] | 450.7 [450.2, 451.3] | 652.0 [650.2, 653.0] |
| `processes-2` | 5.738 [5.725, 5.743] | 0.937 [0.936, 0.939] | 344.9 [344.3, 345.7] | 358.9 [358.8, 360.1] |
| `processes-4` | 5.692 [5.677, 5.701] | 0.930 [0.928, 0.933] | 694.9 [693.2, 696.8] | 716.6 [715.0, 718.2] |

What the table shows:
- **Best throughput: `threads-4`, 7.589 img/s, 1.240x [1.239, 1.245].** `threads-3` gives 1.219x and `threads-2` 1.172x.
- **`engine-1` is 1.003x.** The new decoder with one worker is as fast as the baseline. The thread gains come from concurrency, not from a faster single decode.
- **Lock-step gains only a few percent:** 1.053x at K = 2 and 1.038x at K = 4.
- **The multi-process control loses throughput:** 0.937x with 2 processes and 0.930x with 4.
- **The same-session controls are slower than the baseline.** Upstream HPCM is 4.6% below native-overlap (0.954x [0.950, 0.956]), and native-serial is 0.8% below (0.992x [0.989, 0.994]). The baseline is therefore the fastest of the three one-at-a-time decoders, and the thread gains come on top of it.
- **The upstream gap agrees with earlier evidence.** `docs/exact-gpu-evidence.md` found native-overlap's latency 5.0% lower than upstream's on the Kodak reporting split (5.2% on development), over three sessions. The smaller 1.9% in `docs/overlap-evidence.md` measured fusion overlap alone against stock HPCM, without this repository's native rANS decoder.
- **The three processes agree closely.** No throughput range is wider than 0.5% of its median.

### Development split: photos seen before (Kodak 01-06, 6 photos)

| Variant | Throughput (img/s) | Speedup vs serial-session | p50 latency (ms) | p90 latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `serial-session` | 6.076 [6.074, 6.076] | 1.000 [1.000, 1.000] | 165.9 [165.8, 165.9] | 168.1 [168.1, 169.3] |
| `upstream-serial` | 5.795 [5.793, 5.807] | 0.954 [0.954, 0.956] | 173.9 [173.7, 174.1] | 175.5 [175.5, 176.1] |
| `native-serial` | 6.027 [6.017, 6.031] | 0.992 [0.991, 0.993] | 167.2 [167.2, 167.4] | 169.8 [169.1, 170.0] |
| `engine-1` | 6.092 [6.089, 6.093] | 1.003 [1.002, 1.003] | 165.3 [165.3, 165.4] | 167.5 [167.0, 167.7] |
| `threads-2` | 7.113 [7.103, 7.120] | 1.171 [1.169, 1.172] | 278.8 [278.3, 279.1] | 284.9 [284.6, 285.4] |
| `threads-3` | 7.378 [7.343, 7.382] | 1.215 [1.208, 1.215] | 400.5 [399.4, 401.3] | 431.8 [428.6, 432.1] |
| `threads-4` | 7.371 [7.353, 7.388] | 1.214 [1.210, 1.216] | 497.1 [497.1, 501.6] | 535.9 [535.3, 537.7] |
| `lockstep-2` | 6.339 [6.330, 6.346] | 1.043 [1.042, 1.045] | 311.3 [310.5, 311.6] | 314.5 [313.8, 314.8] |
| `lockstep-4` | 6.347 [6.337, 6.353] | 1.044 [1.043, 1.046] | 395.0 [394.4, 395.4] | 479.5 [478.6, 480.2] |
| `processes-2` | 5.690 [5.685, 5.691] | 0.937 [0.936, 0.937] | 348.8 [348.5, 349.0] | 358.8 [358.4, 359.4] |
| `processes-4` | 5.618 [5.598, 5.629] | 0.924 [0.921, 0.927] | 696.1 [694.7, 700.0] | 711.8 [711.8, 713.7] |

The ranking is the same as on the reporting split, with one exception: `threads-4` gains nothing over `threads-3` here (1.214x against 1.215x). A likely reason, not separately measured: a pass holds only 6 photos, so with 4 workers the last 2 photos of every pass run with only 2 images in flight.

## 2. What helped and what stalled: the timelines

**Source.** Every value in sections 2 and 3 is printed by this command (CPU only, read-only, JSON output):

```
.venv/bin/python scripts/analyze_parallel_timelines.py
```

By default it reads the three Kodak reports and, for one cross-check, `results/spike-concurrency-20261120/summary.json`. It uses two fields of each report:
- `timeline`: one untimed pass per variant over all 24 photos, as tuples `(phase, image, start_ns, end_ns, worker)`;
- `phase_breakdown_ms`: each phase's time summed over that pass and divided by the 24 images.

Each value is computed inside one process, then given as the median [min, max] across the three processes.

### 2.1 Per-image phase breakdown

The phases, as `hpcm_parallel/decoder.py` records them:

- **hyper:** builds the hyperprior (z) indices, runs `h_s`, and blocks on copying the first latent step's table indices to the host.
- **prior:** latent steps 2-11. Each step uploads the previous symbols, updates the latent and runs the prior networks. It then builds the table indices and blocks on copying them to the host. Last, it launches the deferred attention update.
- **rans:** CPU rANS for one entropy step. There are 12 per image: z plus 11 latent steps. The native coder releases Python's GIL while it runs.
- **synthesis:** runs after the last rANS. It does the final latent update, then `g_s`, then a clamp, and ends with a stream synchronize.

Per image, `engine-1` (one image at a time):

| Phase | ms per image | Share |
| --- | ---: | ---: |
| hyper | 4.05 [4.05, 4.07] | 2.5% |
| prior | 80.73 [80.71, 80.78] | 49.6% |
| rans | 3.25 [3.14, 3.35] | 2.0% |
| synthesis | 74.85 [74.69, 75.00] | 46.0% |
| total | 162.91 [162.80, 162.98] | 100% |

The `serial-session` timeline records only the whole decode: 164.03 [163.87, 164.16] ms per image.

The prior time per step shows where the 81 ms go. Each value is the median over the 24 images; the process ranges are all within 0.25 ms.

| Latent steps | Resolution | Prior ms per step |
| --- | --- | --- |
| 2 (s1) | quarter | 1.34 |
| 3-5 (s2) | half | 3.22, 2.34, 2.37 |
| 6-11 (s3) | full latent resolution | 11.11, 10.82, 11.78, 12.48, 12.61, 12.58 |

About 71 of the 81 ms belong to the six full-resolution steps.

### 2.2 Where the GPU idles in serial decoding

- **Twelve synchronization points per image.** Every entropy step ends by copying its table indices to the host, and the copy blocks. Native-overlap launches the attention update before the CPU rANS, so the GPU still has that work queued. After it, the GPU waits for the host to decode the symbols, upload them and issue the next step's kernels.
- **The host timeline accounts for little idle time.** In the `engine-1` timeline pass, only 2.1% [2.1, 2.2] of the wall time has no GPU-side phase open (pure CPU rANS).
- **The rest is hidden inside the GPU-side phases.** `threads-2` gains 17%, about eight times that host-only share. Most of the idle GPU time must therefore fall inside the hyper, prior and synthesis phases. There the host is still issuing kernels one by one, or waiting on a copy, and the GPU runs out of queued work. Host timestamps cannot show these gaps, and no GPU-side trace was recorded.
- **An independent indication agrees.** In the development headroom spike, one process decoding one image at a time kept the GPU busy 76.1% and 73.5% of the time (two rounds of nvidia-smi sampling, `results/spike-concurrency-20261120/summary.json`). So the GPU was idle about a quarter of the time. That spike is a development probe on older code with coarse sampling, not part of this campaign.

### 2.3 What threads overlap, and why the gain flattens at 3-4

| Workers | Throughput, reporting (img/s) | Gain over one fewer worker | Mean images in flight | Prior stretch | Synthesis stretch | rANS stretch | p50 latency, reporting (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `engine-1` | 6.133 | - | 1.00 | 1.00 | 1.00 | 1.00 | 165.2 |
| `threads-2` | 7.171 | +16.9% [16.6, 17.0] | 1.99 [1.99, 2.00] | 1.91 [1.91, 1.92] | 1.49 [1.47, 1.49] | 1.00 [0.96, 1.03] | 280.0 |
| `threads-3` | 7.461 | +4.0% [4.0, 4.1] | 2.95 [2.94, 2.97] | 2.75 [2.69, 2.86] | 2.06 [1.99, 2.07] | 1.01 [0.95, 1.01] | 394.1 |
| `threads-4` | 7.589 | +1.9% [1.7, 1.9] | 3.89 [3.81, 3.90] | 3.55 [3.55, 3.58] | 2.56 [2.40, 2.65] | 1.10 [1.00, 1.10] | 500.2 |

How to read the columns:
- *Stretch* is a phase's per-image time divided by its `engine-1` time, in the same process.
- *Mean images in flight* is the summed per-image decode spans divided by the timeline pass's wall time.
- *Gain* is each process's throughput ratio to one fewer worker.
- The hyper phase (2.5% of a decode) stretches 2.4x, 4.1x and 8.7x [6.0, 9.1], with a wide range.

What the threads do:
- **CPU rANS runs truly in parallel.** Its per-image time barely changes with K, because the native coder releases the GIL and the CPU has 16 threads. The host-only time is fully hidden: the share of the pass with no GPU-side phase open falls from 2.1% to at most 0.05%.
- **The images share the GPU.** Every image's prior and synthesis take longer as K grows. The prior stretches almost in proportion to K: 1.91x at K = 2 and 3.55x at K = 4. Each prior step ends in a blocking copy, so it waits for its own kernels, and those now share the GPU with the other images' work.
- **K = 2 fills most of the idle gaps.** It gains 16.9%. After that the GPU is close to saturated: K = 3 adds 4.0% and K = 4 only 1.9%. Each extra image in flight adds 106-115 ms to every image's p50 latency.
- **The workers are not starved.** At K = 4 there are 3.8-3.9 images in flight; the workers are waiting on the shared GPU.
- **Open question:** whether the plateau is the GPU itself or Python's GIL serializing kernel launches across threads (section 7).

### 2.4 Lock-step: exact, but only about 1.05x

`decode_lockstep` (`hpcm_parallel/scheduler.py`) groups consecutive files with the same padded shape into chunks of at most K. The timeline shows four reasons for the small gain:

1. **Orientation limits the chunk sizes.** By orientation, the reporting split falls into consecutive runs of 2, 2, 6, 3 and 5 photos. So `lockstep-4` decodes 7 chunks of 2, 2, 4, 2, 3, 4 and 1 photos (a mean of 2.6), and `lockstep-2` decodes 10 chunks, two of them single photos. These sizes follow from the manifest's `hw` field and the grouping code.
2. **Synthesis is not batched.** `h_s` and `g_s` run per image because their output changes with batch size on this GPU, which would break exactness (comment in `hpcm_parallel/decoder.py`). Synthesis, 46% of a decode, therefore gets no batching gain.
3. **Batching the prior saves little.** The table below gives per-image times by chunk size from the `lockstep-2` and `lockstep-4` timeline passes: the median over a process's chunks of that size, then the median [min, max] across processes. Both orientations are included.

   | Chunk size B | Chunks per process | Prior ms per image | GPU-side ms per image (hyper + prior + synthesis) |
   | ---: | ---: | ---: | ---: |
   | 1 | 6 | 79.8 [79.5, 80.1] | 156.7 [156.4, 157.1] |
   | 2 | 12 | 73.1 [73.0, 73.4] | 152.6 [152.3, 152.8] |
   | 3 | 2 | 77.4 [77.1, 77.4] | 152.0 [151.9, 152.1] |
   | 4 | 3 | 81.2 [80.9, 82.1] | 159.4 [159.4, 160.1] |

   A chunk of 2 saves about 7 ms of prior per image. A chunk of 4 saves nothing: it costs slightly more per image than decoding alone.
4. **A chunk is still one dependency chain.** Its 12 steps block on host copies just as a single image's do. The chunk's rANS streams run on parallel CPU threads, but rANS is only 2% of the time. Batching makes kernels bigger; it does not fill the idle gaps with other work, which is what threads do.

The result is a few percent at most, as measured: 1.053x for `lockstep-2` and 1.038x for `lockstep-4`. `lockstep-4` is no better than `lockstep-2`, because its chunks average 2.6 photos and its full chunks of 4 cost as much per image as decoding alone.

### 2.5 The multi-process control: time-slicing

- **Throughput drops below the baseline.** `processes-2` gives 0.937x [0.936, 0.939] and `processes-4` 0.930x [0.928, 0.933] on the reporting split.
- **Per-image latency grows linearly with the number of processes.** The p50 is 344.9 ms, 2.08x the baseline's, at 2 processes and 694.9 ms, 4.19x, at 4. In the timeline pass, a child's decode takes 343.8 [342.4, 345.4] ms at 2 and 703.8 [700.3, 706.9] ms at 4, against 164.0 ms for `serial-session`.
- **Why:** each process has its own CUDA context, and without MPS the GPU time-slices between contexts instead of running their kernels together. Each process gets about 1/K of the GPU, and switching costs a few percent more. This mechanism is standard CUDA behavior and was not separately measured. The development spike showed the same pattern (0.92-0.96x, `results/spike-concurrency-20261120/summary.json`).
- **Memory cost:** every process also loads its own copy of the model.

## 3. Amdahl analysis

**Model.** With K images in flight, let s be the fraction of one image's decode that needs the GPU to itself. Only the remainder can overlap with other images. Amdahl's law then bounds the speedup:

S(K) = 1 / (s + (1 - s) / K), with the limit S(infinity) = 1 / s.

### 3.1 Estimating s from the phase timelines

**Method.**
- Take the `engine-1` phase breakdown (section 2.1): the same engine with one worker, per process.
- Host timestamps show which phase the host is in, not whether the GPU is executing. So assign each phase to "needs the GPU alone" or "can overlap" under two stated assumptions, which bound s from both sides:
  - **(a) Upper bound on s:** every GPU-side phase (hyper, prior, synthesis) holds the GPU for its whole duration, and only CPU rANS overlaps. This gives s = 1 - rans / total.
  - **(b) Lower bound on s:** only synthesis holds the GPU (the full-image `g_s` convolutions), and both the 12-step prior loop and rANS overlap. This gives s = synthesis / total.
- Compute s and the predictions per process. The prediction ranges across processes are within 0.002, so the medians are shown.

| | s | S(2) | S(3) | S(4) | S(infinity) |
| --- | ---: | ---: | ---: | ---: | ---: |
| (a) all GPU-side phases serial | 0.980 [0.979, 0.981] | 1.010 | 1.013 | 1.015 | 1.020 |
| (b) only synthesis serial | 0.459 [0.459, 0.460] | 1.370 | 1.563 | 1.682 | 2.18 |
| Measured `threads-K`, reporting | | 1.172 [1.170, 1.173] | 1.219 [1.216, 1.221] | 1.240 [1.239, 1.245] | |
| Measured `threads-K`, development | | 1.171 [1.169, 1.172] | 1.215 [1.208, 1.215] | 1.214 [1.210, 1.216] | |

**Result: the measurement falls inside the bracket, far from both ends.**
- **Assumption (a) is refuted.** The measured 1.24x exceeds its ceiling of 1.020x, so the GPU-side phases are not GPU-busy from start to end (section 2.2).
- **Assumption (b) overshoots by 17% at K = 2, 28% at K = 3 and 36% at K = 4.** The prior loop does not overlap freely; it is the phase that stretches most under concurrency (section 2.3).

The phase timelines alone therefore bound s between 0.46 and 0.98. They cannot pin it down, because the idle time sits inside the phases.

### 3.2 The serial fraction implied by the measurement (Karp-Flatt)

The experimentally determined serial fraction is e(K) = (1/S(K) - 1/K) / (1 - 1/K), computed per process from the measured speedups:

| K | e, reporting | e, development |
| ---: | ---: | ---: |
| 2 | 0.707 [0.705, 0.710] | 0.708 [0.707, 0.711] |
| 3 | 0.731 [0.728, 0.733] | 0.735 [0.735, 0.741] |
| 4 | 0.742 [0.738, 0.743] | 0.765 [0.763, 0.768] |

- **About three quarters of a serial decode behaves as non-overlappable:** e is 0.71-0.74 on the reporting split.
- **e rises with K.** A fixed serial fraction would give a constant e. The rise means that contention overhead grows with every image added, which is why K = 4 gains so little.
- **A cross-check, independent of these timelines.** Take the spike's single-process GPU-busy share (73.5% and 76.1%, section 2.2) as s. Amdahl then predicts S(2) = 1.14-1.15, S(3) = 1.19-1.21, S(4) = 1.22-1.25 and S(infinity) = 1.31-1.36. The measured reporting speedups are between 0.6% below and 3.1% above these values. The spike is a development probe, so this is supporting evidence, not proof. It does fit a simple picture: the serial part is the time the GPU spends executing kernels, and what threads overlap is its idle time.
- **Implication.** With s near 0.75, overlapping independent decodes on this GPU has an Amdahl bound of 1/e, about 1.35-1.41x (e = 0.71-0.74; e rises with K, so 1/e is a rough bound). `threads-4` already reaches 1.24x, and 512 px tiles plateau at the same level: 4 workers decode tiles about 1.24x faster than 1 worker (section 5.1). 256 px tiles reach 1.28-1.30x over their slower one-worker decode. More workers would add little. Going further needs the GPU work itself to get faster, which was not attempted here.

## 4. Latency trade-off

**Definitions** (runner metadata `timing.latency`):
- For `threads-K` and `engine-1`, latency is the service time of one image: from the moment a worker starts its job to the moment that worker's stream is synchronized. Queue wait is excluded.
- For `lockstep-K`, latency is the chunk's service time, shared by every image in the chunk.
- For the serial variants and `processes-K`, latency runs from decode start to the image being ready (CUDA synchronized).

| Variant | p50 (ms) | p90 (ms) | p50 vs `serial-session` |
| --- | ---: | ---: | ---: |
| `serial-session` | 165.8 | 167.6 | 1.00 |
| `engine-1` | 165.2 | 167.1 | 1.00 |
| `threads-2` | 280.0 | 288.7 | 1.69 |
| `threads-3` | 394.1 | 420.5 | 2.38 |
| `threads-4` | 500.2 | 605.9 | 3.02 |
| `lockstep-2` | 311.9 | 314.6 | 1.88 |
| `lockstep-4` | 450.7 | 652.0 | 2.72 |
| `processes-2` | 344.9 | 358.9 | 2.08 |
| `processes-4` | 694.9 | 716.6 | 4.19 |

These are reporting-split medians across processes; the ranges are in section 1.

- **Threads improve throughput, not single-photo latency.** Every image in flight shares the GPU, so each one takes longer. At K = 4, an image needs 3.0x its solo time, in exchange for 1.24x more images per second.
- **Lock-step p90 is a full chunk.** The `lockstep-4` p90 of 652 ms is the service time of a full chunk of 4 (647 [645, 649] ms in the timeline pass).
- **Queue wait makes the real picture worse.** Because it is excluded, an image submitted last in a pass waits longer still before its result.
- **No multi-image variant lowers single-photo latency.** The best one, `engine-1`, is within 0.3% of the baseline. Part 2 (tiles) is the attempt at single-photo latency.

## 5. Part 2: tile-parallel decoding

**Datasets**
- CLIC: the full CLIC 2020 professional validation set, 41 photos at native resolution, from 0.2 to 2.8 megapixels (median 2.8; 23 of them are 2048 px wide, 12 exactly 2048x1365) (`docs/clic2020-native-manifest.json`).
- Tecnick: 100 photos at 1200x1200 (`docs/research-assets.json`, `tecnick` entry).

**Coding**
- Each photo is encoded twice: as an unchanged whole-image HPCM file, and as a tiled container.
- The tiles of the container are standard HPCM files of 512x512 or 256x256 crops; edge tiles take the remainder.
- A 2048x1365 CLIC photo has 12 tiles at 512 px and 48 at 256 px. A Tecnick photo has 9 and 25.

**Variants**
- `whole`: a native-overlap session decode of the whole-image file.
- `tiled-1`, `tiled-2` and `tiled-4`: the `ParallelDecoder` decodes the tiles with 1, 2 or 4 workers, then stitches them.
- `lockstep-4`: same-shape tiles decoded in lock-step chunks of 4. It is timed because its exact audit passed.

**Timing** (`scripts/evaluate_tiled_decoding.py`)
- Checkpoint 0.0067. Each photo and variant gets 1 warm-up and 5 timed decodes, with the starting variant rotating each round.
- The tile runs used only 5 of the 9 cyclic offsets (`scripts/evaluate_tiled_decoding.py:88`), so the 256 px variants never went first. Per round and variant, the median over photos of sample divided by that photo's median stays within 1.12% of 1 in every included run (0.61% on CLIC, 0.95-1.12% on Tecnick).
- The timer is CUDA-synchronized around the complete decode of the saved file. A photo's latency is the median of its 5 samples.

**Statistics** (aggregator)
- Per process, *latency* is the median over photos of the per-photo medians.
- *Speedup vs whole* is 1 / the geometric mean over photos of (variant / whole).
- Each value is then the median [min, max] across 3 processes.

**Rate cost**
- The full run of each dataset (s1b for CLIC, s1 for Tecnick) also encoded every photo at all six Base MSE rates.
- bpp counts every byte of the complete file. PSNR is computed on float RGB against the original.
- *BD-rate* (`hpcm_parallel/analysis.py`) is the classic Bjontegaard measure on the dataset-mean curves: a cubic fit of log10 bpp against PSNR, integrated over the common PSNR interval only.

**Memory**
- `torch.cuda.max_memory_allocated` during each timed call, including the resident model.
- Per process, the maximum over photos; then the range across processes.

**Runs**
- CLIC: `results/tiled-clic-20261127-s1b` (full rate sweep), `-s2` and `-s3` (timing only).
- Tecnick: `results/tiled-tecnick-20261127-s1` (full rate sweep), `-s2` and `-s3` (timing only).
- Aggregate: `results/tiled-decoding-aggregate-20261127.json`, whose `rd_source` is s1b for CLIC and s1 for Tecnick.

### 5.1 CLIC (41 photos): latency, speedup and memory beside the rate cost

| Tile size | Variant | Latency (ms) | Speedup vs whole | Peak GPU memory (MiB) |
| --- | --- | ---: | ---: | ---: |
| none | `whole` | 1393.1 [1390.2, 1394.9] | 1.000 | 3246 [3246, 3246] |
| 512 | `tiled-1` | 1290.7 [1289.0, 1292.2] | 1.052 [1.048, 1.052] | 1615 [1615, 1615] |
| 512 | `tiled-2` | 1114.3 [1113.9, 1114.5] | 1.215 [1.214, 1.216] | 1754 [1738, 1754] |
| 512 | `tiled-4` | 1037.2 [1036.8, 1037.3] | 1.294 [1.293, 1.294] | 1880 [1842, 1906] |
| 512 | `lockstep-4` | 1240.0 [1238.0, 1240.6] | 1.096 [1.095, 1.098] | 1741 [1741, 1741] |
| 256 | `tiled-1` | 1703.9 [1699.0, 1707.0] | 0.800 [0.796, 0.801] | 1503 [1503, 1503] |
| 256 | `tiled-2` | 1430.8 [1428.9, 1432.0] | 0.953 [0.953, 0.954] | 1539 [1537, 1539] |
| 256 | `tiled-4` | 1314.8 [1314.3, 1317.0] | 1.034 [1.033, 1.034] | 1574 [1566, 1580] |
| 256 | `lockstep-4` | 1299.4 [1298.2, 1299.9] | 1.046 [1.044, 1.046] | 1564 [1564, 1564] |

| Tile size | BD-rate vs whole | bpp at 0.0067, whole to tiled | PSNR at 0.0067, whole to tiled (dB) |
| --- | ---: | ---: | ---: |
| 512 | +3.25% | 0.1990 to 0.2047 (+2.9%) | 33.99 to 33.97 (-0.02) |
| 256 | +11.15% | 0.1990 to 0.2203 (+10.7%) | 33.99 to 33.94 (-0.05) |

- **512 px tiles pay.** `tiled-4` cuts the median latency from 1393.1 to 1037.2 ms, a per-photo geometric-mean speedup of 1.294x (the ratio of the two medians is 1.343x), at a BD-rate of +3.25%. Even `tiled-1` is 5% faster than `whole` on CLIC; the reason was not investigated.
- **256 px tiles do not pay.** `tiled-1` is 0.800x, and 4 workers only recover to 1.034x, at a BD-rate of +11.15%.
- **Lock-step loses to threads at 512 px (1.096x against 1.294x), but edges ahead at 256 px** (1.046 [1.044, 1.046] against 1.034 [1.033, 1.034]), where both are near or below whole. On Tecnick the same holds at 256 px (0.981 [0.980, 0.981] against 0.963 [0.962, 0.963]).
- **Strong scaling plateaus where the Kodak threads do.** From 1 worker to 2 and 4 workers, latency falls by 1.16x and 1.24x at 512 px, and by 1.19x and 1.30x at 256 px (ratios of the median latencies in the table). Gains plateau near 1.24x for threads (`threads-4` over `engine-1` on Kodak, section 3.2) and for 512 px tiles; 256 px tiles reach 1.28-1.30x over their slower one-worker decode.

### 5.2 Tecnick (100 photos, 1200x1200)

| Tile size | Variant | Latency (ms) | Speedup vs whole | Peak GPU memory (MiB) |
| --- | --- | ---: | ---: | ---: |
| none | `whole` | 672.7 [672.4, 673.2] | 1.000 | 1549 [1549, 1549] |
| 512 | `tiled-1` | 695.7 [695.0, 696.6] | 0.966 [0.964, 0.968] | 765 [765, 765] |
| 512 | `tiled-2` | 601.2 [600.0, 601.4] | 1.119 [1.118, 1.121] | 904 [904, 904] |
| 512 | `tiled-4` | 560.6 [560.0, 561.0] | 1.199 [1.199, 1.200] | 1055 [1054, 1055] |
| 512 | `lockstep-4` | 661.9 [661.3, 662.3] | 1.016 [1.015, 1.017] | 789 [789, 789] |
| 256 | `tiled-1` | 890.9 [888.6, 893.0] | 0.755 [0.752, 0.757] | 661 [661, 661] |
| 256 | `tiled-2` | 754.5 [753.1, 755.1] | 0.891 [0.890, 0.893] | 695 [695, 695] |
| 256 | `tiled-4` | 698.7 [698.2, 699.1] | 0.963 [0.962, 0.963] | 760 [757, 766] |
| 256 | `lockstep-4` | 685.5 [685.0, 686.0] | 0.981 [0.980, 0.981] | 701 [701, 701] |

| Tile size | BD-rate vs whole | bpp at 0.0067, whole to tiled | PSNR at 0.0067, whole to tiled (dB) |
| --- | ---: | ---: | ---: |
| 512 | +4.30% | 0.1961 to 0.2041 (+4.0%) | 34.16 to 34.14 (-0.02) |
| 256 | +11.28% | 0.1961 to 0.2176 (+10.9%) | 34.16 to 34.11 (-0.05) |

- **512 px tiles with 4 workers pay:** 1.199x (per-photo geometric mean; the medians 672.7 and 560.6 ms agree at 1.200), at a BD-rate of +4.30%.
- **`tiled-1` is 3% slower than `whole` here (0.966x).** At 1200 px, five of the nine 512 px tiles are edge tiles only 176 px wide or tall.
- **256 px tiles are slower than whole even with 4 workers** (0.963x), at a BD-rate of +11.28%.
- **Strong scaling from 1 worker:** 1.16x with 2 workers and 1.24x with 4 at 512 px; 1.18x and 1.28x at 256 px.
- **Tecnick has only the `all` split.** The aggregate's `split_note` reads: "no split labels in manifest; development photos not held out". Two Tecnick photos (001 and 002) were used in the integration tests.

### 5.3 Rate-quality tables

These are mean bpp and mean PSNR over the photos at each released rate (41 CLIC photos, 100 Tecnick photos), from the aggregate's `rd_table`. The same table feeds the BD-rate.

CLIC:

| Rate | Whole bpp | Whole PSNR (dB) | 512 bpp | 512 PSNR (dB) | 256 bpp | 256 PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0018 | 0.0922 | 31.22 | 0.0975 | 31.19 | 0.1124 | 31.15 |
| 0.0035 | 0.1314 | 32.52 | 0.1370 | 32.50 | 0.1520 | 32.47 |
| 0.0067 | 0.1990 | 33.99 | 0.2047 | 33.97 | 0.2203 | 33.94 |
| 0.013 | 0.2969 | 35.53 | 0.3029 | 35.51 | 0.3188 | 35.49 |
| 0.025 | 0.4242 | 37.03 | 0.4307 | 37.02 | 0.4471 | 37.00 |
| 0.0483 | 0.6036 | 38.50 | 0.6100 | 38.49 | 0.6267 | 38.47 |

Tecnick:

| Rate | Whole bpp | Whole PSNR (dB) | 512 bpp | 512 PSNR (dB) | 256 bpp | 256 PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0018 | 0.0999 | 31.38 | 0.1071 | 31.34 | 0.1200 | 31.31 |
| 0.0035 | 0.1365 | 32.72 | 0.1439 | 32.69 | 0.1570 | 32.65 |
| 0.0067 | 0.1961 | 34.16 | 0.2041 | 34.14 | 0.2176 | 34.11 |
| 0.013 | 0.2818 | 35.65 | 0.2900 | 35.62 | 0.3040 | 35.61 |
| 0.025 | 0.3948 | 37.08 | 0.4035 | 37.07 | 0.4179 | 37.05 |
| 0.0483 | 0.5613 | 38.47 | 0.5703 | 38.45 | 0.5851 | 38.44 |

Tiling costs bits and a little PSNR at every rate. Each tile is coded without its neighbours' context and carries its own container, so the cost grows with the number of tiles. 256 px tiles mean roughly 3-4 times as many tiles, and their BD-rate is 2.6-3.4 times larger.

### 5.4 Peak GPU memory

- **Tiling lowers peak memory,** since only a few tiles are decoded at any one time.
- **Each extra worker adds memory** for one more tile in flight.
- **With 4 workers on 512 px tiles,** the peak falls from 3246 to 1880 MiB on CLIC (42% lower) and from 1549 to 1055 MiB on Tecnick (32% lower).
- **All values include the resident model,** and no variant ran out of memory.

### 5.5 CLIC per-label breakdown

The labels come from the manifest: the photos are sorted by a SHA256 key, the first 6 are `reporting`, the next 2 `development`, and the other 33 `reserved`.

512 px tiles, speedup vs whole:

| Label | Photos | `whole` (ms) | `tiled-1` | `tiled-2` | `tiled-4` | `lockstep-4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 41 | 1393.1 [1390.2, 1394.9] | 1.052 [1.048, 1.052] | 1.215 [1.214, 1.216] | 1.294 [1.293, 1.294] | 1.096 [1.095, 1.098] |
| development | 2 | 1394.1 [1387.5, 1397.6] | 1.079 [1.072, 1.080] | 1.249 [1.247, 1.249] | 1.340 [1.339, 1.340] | 1.125 [1.123, 1.125] |
| reporting | 6 | 649.4 [633.8, 652.3] | 1.010 [0.999, 1.011] | 1.175 [1.170, 1.178] | 1.238 [1.236, 1.241] | 1.058 [1.052, 1.060] |
| reserved | 33 | 1394.8 [1394.4, 1395.0] | 1.058 [1.056, 1.058] | 1.220 [1.220, 1.221] | 1.302 [1.301, 1.302] | 1.102 [1.102, 1.103] |

256 px tiles, speedup vs whole:

| Label | Photos | `whole` (ms) | `tiled-1` | `tiled-2` | `tiled-4` | `lockstep-4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 41 | 1393.1 [1390.2, 1394.9] | 0.800 [0.796, 0.801] | 0.953 [0.953, 0.954] | 1.034 [1.033, 1.034] | 1.046 [1.044, 1.046] |
| development | 2 | 1394.1 [1387.5, 1397.6] | 0.815 [0.807, 0.818] | 0.971 [0.971, 0.972] | 1.058 [1.057, 1.059] | 1.070 [1.069, 1.072] |
| reporting | 6 | 649.4 [633.8, 652.3] | 0.769 [0.759, 0.771] | 0.918 [0.917, 0.921] | 0.994 [0.990, 0.995] | 1.006 [0.998, 1.008] |
| reserved | 33 | 1394.8 [1394.4, 1395.0] | 0.805 [0.802, 0.806] | 0.959 [0.958, 0.960] | 1.040 [1.039, 1.040] | 1.052 [1.051, 1.052] |

- **The reporting photos are smaller and gain less.** They range from 0.6 to 2.8 megapixels (about 1.3 at the median), and their whole decode takes 649.4 ms. With 512 px tiles they gain 1.238x; with 256 px tiles they lose (0.994x).
- **The larger photos gain more.** The reserved photos (median 2.8 megapixels) gain 1.302x, and the two development photos 1.340x.
- **BD-rate, rate-quality and memory are dataset-wide only;** the aggregate does not split them by label.
- **Only the reserved photos are clean of development use.** Development checks, integration tests and the demo used both development photos and two reporting photos, `philipp-reiner-207` and `michael-durana-82941` (`results/tiled-clic-dev-check-20261127`, `results/m2-parallel-verify-20261127/integration.log`), and the aborted s1 run touched the 6 reporting photos plus `zugr-108`. None of the 33 `reserved` photos (1.302x) was used by any of these, so that label is the cleanest subset, though no label is wholly unseen.

### 5.6 Failures and aborted runs

- **The six counted tile runs have no failures.** Each has `complete: true` and `failures: []`, and every photo has timings for all 9 timed variants (`whole` plus four variants at each tile size).
- **The battery-aborted run is excluded.** `results/tiled-clic-20261127-s1` appears in the aggregate's `failures` with kind `aborted` and is not counted.
- **The CLIC `incomplete: true` flag is a listing artifact.** The aggregator sets it because the aborted directory is among the CLIC sources, not because a counted run is incomplete.

### 5.7 Seams and the demo

- **The tile seam is visible.**
  - The demo run `results/demo-20261127-150854` used the earlier page, `scripts/demo_parallel.py`, as a single illustrative run. It decoded CLIC `philipp-reiner-207` (1440x900) whole and as six 512 px tiles with 4 workers.
  - Its `seam.png` shows a 96x96 pixel crop across the first tile boundary, enlarged 4x, with the whole decode beside the tiled decode.
  - In the tiled crop, the boundary shows as a vertical line where tone and texture change. The whole decode has no such line.
  - For that photo, the tiled file is 68,524 bytes against 67,956 (+0.8%), and the PSNR is 30.42 dB against 30.45 dB (`demo.json`).
- **The metrics miss the seam.** Neither PSNR nor BD-rate captures it, and no perceptual metric was measured.
- **The class demo is now the decoder-ladder page, `scripts/demo_live.py`.** It shows the same kind of seam zoom: 96 px crops at 512 px tile boundaries (`hpcm_demo/ladder.py`). The decoder-ladder demo was verified live on the laptop: the integration test (`results/demo-ladder-verify-20261129.log`, 4 OK) and the full-power session `results/demo-live-20261129-195057` (all exact rungs equal, Kodak identical 24 at K=1-4). No demo timings are quoted here as results.

## 6. Exactness verdicts

**Part 1: all 11 Kodak variants are exact in all 3 processes.**
- Each report has `complete: true`, `failures: []` and `exact: true` for every variant. The aggregate has `failures: []` and `incomplete: false`.
- Every output of every warm-up, timed and timeline pass was compared with `torch.equal` against the audited native-overlap reference, after its timer stopped.
- That makes 864 decodes per in-process variant: 2 x 24 warm-up, plus 11 rounds x 3 passes x 24 photos, plus 24 in the timeline pass.
- A multi-process variant gets 1344, because its children warm up again on every visit.
- Each process therefore compared 10,464 decodes, and the campaign 31,392.

**The reference and the controls were audited at evidence level.**
- The reference decode is native-overlap with the full audit.
- `upstream-serial` and `native-serial` were audited against it on all 24 photos in every process (`control_audit`). The audit compares all 12 residual-symbol and table-index vectors, the latents and the reconstruction.

**Lock-step 2 and 4 are exact.** Each process audited both at evidence level before any timing (`lockstep_audit`: `exact: true`, `first_difference: null`). The aggregate records `lockstep_exact: {"2": true, "4": true}`.

**The thread engine is exact at evidence level.**
- The integration tests `test_single_item_matches_native_overlap_on_full_kodak` and `test_four_workers_exact_on_full_kodak` compare symbols, indices, latents and reconstruction on all 24 Kodak files, with one worker and with four. Both passed in `results/m2-parallel-verify-20261127/integration.log` (head `a9357a2`).
- The decoder packages did not change between `a9357a2` and the campaign revisions: `git diff a9357a2 6fb47af` touches only the runner script among the measured sources.
- Within the Kodak campaign itself, the thread variants were checked on pixels only.

**The 2026-11-20 processes-4 mismatch did not recur, and it stays unexplained.**
- During development on 2026-11-20, one `processes-4` image failed `torch.equal` in one run. That record was not kept, and no difference magnitude was recorded.
- The 2026-11-27 recheck alternated `serial-session` and `processes-4` for 8 rounds (`results/parallel-kodak-processes4-recheck-20261127/report.json`: `complete: true`, `failures: []`).
- That is 984 child decodes, all exact: 8 visits x (2 warm-up passes x 24 + 3 x 6 + 3 x 18), plus 24 in the timeline pass.
- The three campaign processes were also exact for `processes-4`, at 1344 decodes each.
- The recheck's children reported 3674 of 7862 MiB free before and after every pass (`cuda_mem_get_info` in its samples). The recheck therefore ran without memory pressure, so it neither confirms nor refutes memory pressure as the cause.
- `processes-K` is only a control. Still, an exactness failure in multi-process GPU decoding was seen once and has no explanation.

**Part 2: tiled decoding is exact against its own file.**
- Before timing, for every photo and both tile sizes, the one-worker tiled decode was compared at evidence level with a native-overlap decode of every tile.
- `tiled-2`, `tiled-4` and `lockstep-4` were checked against the same per-tile references, and their stitched image was compared with `torch.equal`.
- Every warm-up and timed output was compared with `torch.equal` after its timer: 6 decodes x 9 variants per photo, which is 2,214 per CLIC process and 5,400 per Tecnick process (22,842 in all).
- The tiled decodes used for PSNR at the five non-timing rates were not exactness-audited; only the 0.0067 timing rate was audited per tile.
- The 0.0067 files are byte-identical across the three processes of each dataset (`encode_identical_across_processes: true`).
- A tiled file is a different encoding from the whole-image file. Its decode is therefore not pixel-equal to the whole-image decode; that difference is the rate-quality cost and the seam of section 5.

## 7. Limits and incidents

- **One GPU and one checkpoint.** All timing ran on one RTX 3070 Laptop GPU (8 GB) with one checkpoint, `hpcm-base-mse-0.0067`. Nothing here shows how the results move to another GPU, another rate, or a desktop or server card.
- **Narrow resolutions.** Part 1 measured only Kodak (768x512, both orientations). Part 2 measured only CLIC (up to 2048x1365) and Tecnick (1200x1200). Kodak-size photos were not tiled.
- **Development photos have been seen before.** Kodak 01-06 were used throughout development, and the Kodak headline uses the reporting split (07-24). Only the CLIC `reserved` label is clean of development use (section 5.5). Tecnick has no split labels.
- **The GIL-versus-GPU plateau is an open question.** Python's GIL serializing kernel launches across threads, and the GPU itself, both fit the flattening at 3-4 workers. Host timestamps cannot separate them, and no GPU profiler trace was taken. The GPU idle time of section 2.2 is likewise inferred, from host timestamps, the measured speedups and a development nvidia-smi sample. It was not measured directly.
- **The runs used several git revisions, with identical measured sources.** Every aggregate carries revision warnings:
  - Kodak s1 ran at `6ba6ca8`, and s2 and s3 at `6fb47af`. The only change between them is `scripts/evaluate_tiled_decoding.py`, which the Kodak runner does not use.
  - CLIC s1b ran at `067da6f`, and s2 and s3 at `21a7129`. Tecnick s1 and s2 ran at `e354f3d`, and s3 at `21a7129`. Between these revisions only demo code, demo tests and docs changed.
  - Within each workload, the 30 hashed measured sources (`source_sha256`) are byte-identical in every report. The 28 files shared by the Kodak and tile runners (the four decoder packages and the registry) are identical across both campaigns.
  - Uncommitted changes listed in the reports are all outside the measured set. They are the plan document, demo page files, this document as a draft, and, in the Kodak runs, the tile evaluator and the not-yet-committed aggregator.
- **The tile timing protocol was trimmed.** Tile timing uses 1 warm-up and 5 samples per variant per photo, by user decision on 2026-11-27, so that the campaign fits in about 11 GPU-hours. The plan said 3 warm-ups and 10 samples. The change is recorded in `scripts/evaluate_tiled_decoding.py` (`WARMUPS, SAMPLES = 1, 5`) and in each tile report's `timing.protocol_change`. The Kodak protocol is unchanged.
- **A battery incident invalidated one tile run.**
  - The laptop switched to battery at about 17:58 IST on 2026-11-27. The GPU was then power-capped and ran about 4x slower: one whole decode took 5.7 s, against 1.36 s for same-size photos (`results/tiled-clic-20261127-s1/aborted.json`).
  - That run was stopped at 18:02, kept and excluded. It was rerun as `tiled-clic-20261127-s1b` under a driver that waits for AC power and aborts a run if AC drops (sequence in `results/campaign-20261127/status`).
  - `results/campaign-20261127/power.log` has a reading about every 15 s from 18:03 IST on 2026-11-27 to 02:16 on 2026-11-28. All 168 entries showing AC offline fall between 18:03:04 and 18:47:01. s1b started at 18:47:34, so no counted tile run ran on battery.
  - The Kodak runs (15:29-17:01 IST) predate the power log. They finished before the switch, and a check at 17:48 IST found AC online. Their `serial-session` throughput agrees within 0.2% across the three processes.
- **No reduced-precision synthesis.** The optional TF32/FP16 `g_s` stack on top of parallel decoding was not done. All results here are exact FP32 decoding.
- **BD-rate comes from one process per dataset.** It is computed on dataset-mean curves from that process (s1b for CLIC, s1 for Tecnick), not as an average of per-photo BD-rates. The 0.0067 files are byte-identical across processes.
- **No Kodak memory numbers.** The Kodak reports record no peak GPU memory.
- **One cost is excluded from the upstream control.** The timed path of `upstream-serial` leaves out the one-time per-file native preflight that the public upstream path pays (runner metadata `controls`).
- **Seams are not measured.** They are judged only by eye in one demo crop (section 5.7).

## 8. Verdict

On this GPU (RTX 3070 Laptop, checkpoint 0.0067), with exact decoding throughout:

- **Throughput improves, single-photo latency does not.**
  - `threads-4` raises Kodak throughput from 6.117 to 7.589 img/s: 1.240x [1.239, 1.245] the native-overlap baseline, with bit-identical output and no rate cost.
  - The price is latency: each image takes 500.2 ms at p50 instead of 165.8 ms (3.0x).
  - `threads-3` gets almost the same throughput (1.219x [1.216, 1.221]) at a p50 of 394.1 ms. Either suits batch decoding.
  - No multi-image configuration lowers single-photo latency.
- **On large photos, 512 px tiles with 4 workers cut single-photo latency at a few percent BD-rate.**
  - CLIC: the per-photo geometric-mean speedup is 1.294x [1.293, 1.294] (median latency 1393.1 to 1037.2 ms), at a BD-rate of +3.25%.
  - Tecnick: 1.199x [1.199, 1.200] (median latency 672.7 to 560.6 ms), at +4.30%.
  - The other costs are a visible seam at tile boundaries and a separate tiled file format. Peak GPU memory falls (CLIC 3246 to 1880 MiB).
  - Smaller photos gain less: the CLIC reporting photos (about 1.3 megapixels) gain 1.238x.
- **256 px tiles do not pay.** With 4 workers they reach only 1.034x on CLIC and are slower than whole on Tecnick (0.963x), at a BD-rate of about +11%.
- **Lock-step batching and separate processes do not pay.** Lock-step gains 1.04-1.05x on Kodak and at most 1.10x on tiles; it loses to tile threads at 512 px and edges ahead only at 256 px, where both are near or below whole. Separate processes lose: 0.93x.
- **Overlap gains plateau near 1.24x on this GPU.**
  - Threads and 512 px tiles stop near 1.24x over their one-worker version: `threads-4` over `engine-1`, and `tiled-4` over `tiled-1` on both datasets. 256 px tiles reach 1.28-1.30x over their slower one-worker decode.
  - This is consistent with the measured serial fraction of about 0.75: the Amdahl bound 1/e is about 1.35-1.41x (Karp-Flatt e = 0.71-0.74; e rises with K, so 1/e is a rough bound; section 3).
  - Going further needs faster GPU work. Whether the GIL or the GPU sets the plateau remains open.
