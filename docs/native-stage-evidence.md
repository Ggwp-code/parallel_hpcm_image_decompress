# Native entropy controls: real-stage evidence

The corrected study is `results/stage-study-v3/report.json`. It measures CPU main entropy decoding only. It does not establish complete-model acceleration or a novel compression method.

## Corpus and verification

The inputs are decoded residual symbols and CDF indices from all 24 preserved Kodak compressed files: 12,386,304 symbols across hyperprior and main streams, including 13 actual bypass symbols. Tables and per-image arrays have hashes in `docs/hpcm-stage-manifest.json`.

The separate native decoder consumes original streams exactly with linear, binary and dense lookup. Independent stream tests use original encoders on actual stage arrays and compare every decoded integer with the captured photograph reference. Model integration additionally checks symbols, indices, latents and reconstructed tensors on saved files.

Fourteen unit checks and fourteen real-image integration groups passed. Integration includes all Kodak photographs, eight preselected CLIC professional photographs at native resolution, corrupted/truncated files and restoration after an interrupted real decode. The original baseline and overlap source/results remain protected by their manifests.

## Balanced CPU comparison

All four serial cases are interleaved and rotate through every timing position. Each receives 10 warm-ups and 32 measured repetitions. The requested minimum is 30; rounding to 32 provides equal position counts. Every measured output is checked after its timer. Binary lookup was selected using only six development images.

| Native control | Development speedup vs original | Held-out speedup vs original |
| --- | ---: | ---: |
| Linear lookup with prepared tables | 3.771× | 3.827× |
| Binary lookup with prepared tables | 3.931× | 3.920× |
| Dense lookup with prepared tables | 1.606× | 1.597× |

Most improvement comes from the separate prepared-table implementation; replacing linear search with binary search provides a smaller additional gain. These are implementation controls, not a research novelty claim. Main-table storage is 168,240 bytes for linear/binary and 8,032,560 bytes for dense lookup. Table construction is outside CPU decode timers and is reported separately.

All seven stream-count/worker configurations are interleaved within each stage, rotating through every timing position. Requested 30 repetitions become 35 to balance seven cases. Relative to the sum of independently encoded one-stream stage times, held-out aggregate stage speedups are 1.618× for two streams, 2.100× for four, and 1.772× for eight. Eight streams regress against four; more parallelism is not always faster. These sums exclude neural computation, index prediction, transfers and the shared-stream layout of the original file.

A hypothetical 12-byte directory entry per stream plus actual re-encoded payloads produces wide overhead ranges. On held-out images, increases relative to the sum of independently encoded one-stream main-stage payloads range from 0.85–6.73% for two streams, 1.90–14.85% for four, and 4.04–30.93% for eight. This is not complete-file overhead: the reference denominator already restarts every stage, and no new directory/container is implemented.

## Limits and next gate

`stage-study-v1` and `stage-study-v2` remain historical results. V1 had original-first and worker-first timing bias. V2 fixed those comparisons but did not rotate all stream-count cases together or record the reference native binary in its final provenance guard. V3 fixes both: it records and rechecks both reference binaries, build metadata, research decoder source/binary, selected Python sources and corpus identity. It also checks source-file hashes before consuming captured stages.

The next gate compares complete synchronized decoding with original HPCM, the selected strong serial backend, and that backend combined with preserved fusion overlap. It includes all Kodak photographs and eight fixed native-resolution CLIC photographs. Every variant reads the same saved file, so these controls add no compressed bytes. Provisional recovered Kodak results and the separate native-resolution experiment are documented in [full-model evidence](native-full-evidence.md).

Adaptive allocation remains conditional. Further CPU parallelism may have little effect once GPU context computation dominates. A positive research claim requires an implemented decoder-visible stream layout, actual complete-file budgets and gains over the strong serial and fixed-parallel controls.
