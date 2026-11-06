# Critical-path-aware stream allocation for hierarchical neural decoding

Status: research hypothesis, authorized as the next investigation. Original HPCM and the working fusion-overlap implementation remain preserved. A larger speedup or first-of-its-kind contribution is not assumed.

## Research question

For a fixed pretrained HPCM and unchanged latent dependencies, can measured execution costs choose stage-specific entropy-stream partitions and legal CPU/GPU schedules that improve held-out full-image decode latency under a complete-file overhead budget?

This goes beyond one manual overlap: the proposed contribution is a constrained allocation algorithm and evidence explaining when different allocations help, rather than the existence of independent streams.

## Closest prior art and threat to novelty

| Primary source | Already demonstrated | Distinction that needs evidence |
| --- | --- | --- |
| [Recoil, ICPP 2023](https://arxiv.org/html/2306.12141) | Decoder-adaptive rANS parallelism, workload balancing, split metadata and capacity adjustment | Joint allocation across HPCM's heterogeneous stages using full CPU/GPU critical-path costs and a global file-overhead budget |
| [LICoris, ICIP 2022](https://arxiv.org/abs/2208.01641) | CPU/GPU asynchronous pipelining and multiple workers without a new neural architecture | Single-image within-stage latency choices rather than mainly concurrent-frame throughput |
| [JPEG AI overview](https://arxiv.org/abs/2510.13867) | Independent entropy substreams, stream-count/offset signaling, multithreading and interleaving | Measured constrained allocation for a frozen hierarchical codec, validated beyond fixed stream counts |
| [Wavefront parallelization](https://arxiv.org/abs/2607.19082) | Dependency-preserving scheduling and tensorized native entropy interfaces | Keep HPCM's trained stage graph fixed; optimize physical stream allocation and resource scheduling |
| [HPCM](https://arxiv.org/abs/2507.19125) | Hierarchical schedules, context fusion, coding-interface improvements | Isolate deployment decisions from the trained probability model and image representation |

Search absence does not establish novelty. Recoil-style balancing and strong fixed configurations are relevant comparators, not work to omit from the report.

## Preserve working results

`docs/baseline-reference.json` and `docs/overlap-reference.json` identify immutable source and results. New modules, native binaries and output directories remain separate. Do not modify the checkpoint, image transforms, trained context dependencies, reference coder, or working overlap implementation.

## Evidence-first sequence

1. Capture actual integer residuals, probability-table indices and coding tables from saved real-photograph bitstreams. Save source/file/checkpoint hashes, stage IDs, dimensions and fixed split membership. No synthetic latent corpus.
2. Measure stage costs and content variation. Investigate probability-index construction, host transfers, native CDF lookup, rANS decoding, worker launch/barrier and GPU fusion separately. The reference native coder uses a linear CDF search; binary/direct-table search must be considered as stronger serial controls.
3. Implement independent-stream native decoding with actual CPU parallelism, a released GIL and bounded stream reads. Verify exact decoding of real captured symbols and full saved-file reconstruction. A serial implementation and a fixed thread-count benchmark alone do not establish a new allocation method.
4. Calibrate on development images only; freeze the cost model and allocation rule before reporting. Evaluate fixed stream counts, equal-symbol splits, estimated-work splits, CPU-only allocation, and critical-path-aware allocation. Use an image-wise oracle only as an upper-bound diagnostic.

## Proposed cost model and allocation

Each stage has a GPU context-fusion branch and a CPU entropy-decoding branch. A candidate allocation predicts the stage join time using the larger branch, plus probability preparation, transfer, dispatch, synchronization and assembly costs. Optimizing CPU time after it falls below GPU branch time may add overhead without improving the full decoder.

Candidate stream counts begin with 1, 2, 4 and 8. Keep serial stages on a shared rANS state where possible to avoid mandatory per-stage restart overhead. Use independent states only for parallelized work. First compare equal-symbol partitions against measured/estimated-work partitions; retain actual output order.

The encoder can inspect its latent symbols; the decoder cannot inspect undecoded symbols. Any content-dependent boundaries must either be reproducible from decoder-available information or be signaled and counted. Compressed-stream lengths are available to a decoder only after the directory is parsed. Do not use hidden per-image oracle decisions or untransmitted metadata.

Use a bounded discrete allocation search/dynamic program over stage choices and file-overhead budgets, initially 0%, 1%, 3% and 5% above the original complete file. Model byte increments may screen candidates, but final feasibility uses actual complete files. If no candidate meets the budget, use the unchanged serial format rather than silently violating it. Policy execution and parsing stay inside full decode measurements when used there; encoder-side policy work must also be timed and reported.

## Validation and failure conditions

- Keep the 24 real Kodak photographs with IDs 01–06 for development and 07–24 for reporting. Add independently sourced native higher-resolution photographs selected before observing performance; distinguish native images from resized derivatives.
- Exact probability indices, integer residuals, main latents, reconstruction, file integrity, and fresh-decoder operation remain mandatory.
- Compare against the best fixed configuration and an optimized serial implementation; gains over an inefficient linear-search baseline alone do not support the research claim.
- Count full file bytes, every stream restart/directory field, CPU/GPU transfers, dispatch, barriers, reconstruction, policy cost, memory and encoding overhead.
- Repeat independent sessions and rotated same-session controls. Preserve raw samples, profile metadata, code/native hashes, and uncertainty rather than inferring a speedup from microbenchmarks.
- Reject the hypothesis if fixed stream counts or simple balancing match adaptive allocation, policy overhead removes gains, file budgets fail, higher resolutions break generalization, or optimized serial controls remove the benefit.

## Immediate acceptance gate

Complete a real-stage corpus, measured native serial/parallel feasibility and a reviewed implementation/experiment plan. Continue to end-to-end constrained allocation only if the native evidence shows useful headroom. A negative optimized-control result is a decision to redirect the research, not a reason to present a weak baseline as a breakthrough.
