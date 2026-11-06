# Full-model strong serial controls

## Recovered Kodak observations

`results/native-kodak-recovered-v1.json` audits all 24 completed Kodak records in the interrupted `results/native-full-v1` experiment. It validates photograph and compressed-file hashes, container dimensions, all six rotated rounds, all 30 samples per control, reported timing summaries and recorded exact-output counts. The 24 images contribute 2,160 timed reconstructions.

| Fixed split | Images | Native serial speedup vs original | Native plus overlap speedup vs original | Overlap speedup vs native serial |
| --- | ---: | ---: | ---: | ---: |
| Development | 6 | 1.04630× | 1.05451× | 1.00785× |
| Reporting | 18 | 1.04420× | 1.05173× | 1.00722× |

Reporting latency reduction is 4.23% for native serial and 4.92% for native plus overlap. Each photograph has same-session controls; configuration order rotates equally. All variants use the same checkpoint, dependencies and saved file, adding no file bytes.

**These observations are provisional.** The source process stopped after Kodak and one CLIC photograph, before the experiment's final source/binary provenance check and aggregate report. Saved source snapshots and individual records survive. Their recovery does not turn the interrupted experiment into a completed run or establish independent-session reproducibility.

## Native-resolution experiment

`results/native-clic-v1` evaluates all eight preselected native CLIC professional images in a separate session. It records setup/provenance before timing. Six images are reporting and two development; none is resized. The run completed with 720 exact timed reconstructions and a successful final source/native provenance check. `results/native-clic-analysis-v1.json` also validates the early metadata, source snapshots, final report and every saved photo record.

| Fixed split | Images | Native serial speedup vs original | Native plus overlap speedup vs original | Overlap speedup vs native serial |
| --- | ---: | ---: | ---: | ---: |
| Development | 2 | 1.02682× | 1.03063× | 1.00371× |
| Reporting | 6 | 1.03732× | 1.04951× | 1.01175× |

Held-out native-plus-overlap latency reduction is **4.7175%**. Native serial alone reduces latency by **3.5975%**. The reporting set is small, this is one session on one laptop, and no independent-session confidence or device generalization is established. Model/table preparation is outside the timers and reported in `run.json`; timers cover synchronized in-memory full decoding and cropping. Image/file I/O and encoding are excluded.

## Research implication

The reviewed CPU-only v3 study showed 3.920× held-out main entropy acceleration. The completed CLIC experiment used binary lookup selected earlier by v2; v3 independently selected the same lookup. Its archived selection identity remains v2, without relabeling historical measurements. Full-image observations show why that is insufficient to promise a large project result: neural computation dominates and preserved overlap adds little after strong serial optimization.

Separate instrumented native-overlap traces from the interrupted run contain 4.48 ms of CPU entropy annotation spans versus 10.79 ms of GPU fusion spans on the first Kodak image, and 14.12 ms versus 43.65 ms on the first CLIC image. These are diagnostic spans, not clean latency measurements, an exact critical-path decomposition, or a rigorous speedup bound.

Stage-specific stream allocation remains a hypothesis. Its acceptance gate requires useful complete-decoder headroom over optimized serial controls and actual complete-file budget validation. The current evidence does not justify presenting generic independent entropy streams as a research contribution.

## Gate decision and next measured bottleneck

Defer implementing the byte-budgeted entropy-stream allocator. The CPU controls and full-image measurements do not yet show enough remaining entropy-only headroom to justify making it the main research contribution. This is a scope decision, not a proof that all possible adaptive allocation methods fail.

A separate diagnostic on fixed development images used the selected native backend and preserved overlap. Both instrumented reconstructions matched original decoding exactly. The corrected analysis is `results/native-blocks-analysis-v2.json`:

| Development photograph | Complete decode GPU span | Stage-3 prior GPU span | Synthesis GPU span |
| --- | ---: | ---: | ---: |
| Kodak 01, 512 × 768 | 166.91 ms | 57.18 ms | 73.19 ms |
| CLIC zugr-108, 1365 × 2048 | 1341.45 ms | 549.08 ms | 578.28 ms |

These are single-run instrumented annotation interval unions, not clean latency estimates or additive kernel costs. They locate large regions for the next investigation: stage-3 probability prediction and synthesis. Parameters, dependencies, files and exact output requirements remain fixed for any next execution variant.

The initial block-profile summary in `native-blocks-v1/report.json` counted auxiliary cuDNN streams as additional synthesis calls and summed overlapping durations. The raw trace correctly records one call spanning multiple CUDA streams. The corrected analysis groups external call IDs and unions intervals; a regression test uses that actual CLIC trace. Keep the original trace, but use v2 for interpretation.

Next work should establish an exact strong GPU control on those regions and test whether any HPCM-specific reuse or specialization survives comparison. Generic graph capture, compilation or convolution tuning alone must remain implementation controls. A research contribution still requires a distinct method, held-out benefits and independent repetitions; the current 4–5% improvements do not establish one.
