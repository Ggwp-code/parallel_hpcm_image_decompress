# Progress — plan: docs/superpowers/plans/2026-11-06-stage-budget-research.md

- User requested deeper research while preserving working code and real-data validation.
- Existing HPCM and overlap-v1 source/results have separate frozen manifests. No working module changed.
- Prior-art audit: Recoil, LICoris, JPEG AI and wavefront scheduling invalidate generic novelty claims. Candidate distinction is stage-wise global overhead allocation using the full CPU/GPU critical path.
- Pre-flight: actual decoded symbols/indices and shared CDF tables feed native controls; native timing must support the policy before full integration is justified.
- Initial state: Task 1 was in progress. Updated completion and gate decisions appear below.

## Continuation: native controls and validation

- Task 1 complete: all 24 Kodak files yielded 12,386,304 real symbols, including 13 bypass symbols. Corpus hashes are recorded in `docs/hpcm-stage-manifest.json`.
- Separate C++ decoder supports linear, binary and dense lookup, plus released-GIL independent OpenMP streams. Four actual-corpus integration groups passed before model integration.
- Original CPU-only study (`results/stage-study-v1`) is exploratory: original-first and worker-first timing order can bias results. It cannot support final performance claims.
- Regression observed: an empty output list passed the timing checker. Added output-count rejection and a regression test.
- Regression observed: full integration suite failed when two classes set PyTorch interop threads. Thread setup now checks existing state.
- Balanced timing now interleaves all controls and rotates positions equally; requested 30 serial samples become 32 for four controls. Worker comparisons retain 30 samples. Source/binary identity is verified before and after measurement.
- Unit verification: 14 tests passed. Full real-image integration is running, session 67810; native-runtime groups already passed Kodak, recovery, and all eight fixed native-resolution CLIC images.
- Separate `native_evaluate.py` prepares end-to-end comparisons on 24 Kodak plus eight fixed CLIC photographs. Each variant receives 10 warm-ups and 30 timed decodes with exact post-timer checks. Prepared-table costs are reported separately. It has not yet run.
- Independent review identified timing-order bias. The review agent then exhausted its usage allocation before completing review; no completed-review claim is made.
- Ruling: run the corrected CPU study and full-model strong serial controls before implementing adaptive allocation. CPU-only acceleration does not establish a useful full-model critical-path gain.

- Full integration completed: 14 groups passed in 100.131 seconds. No skips.
- Balanced CPU study v2 completed. Development selects binary; held-out CPU main-stream speedup is 3.895798× versus original. Independent-stage aggregate speedups for 2/4/8 streams versus one-stream stages: 1.701665× / 2.463716× / 2.867000×. These are not full-model claims.
- Full-model run started: session 87969, output `results/native-full-v1`. It compares three controls on 24 Kodak and eight fixed CLIC photographs; separate native-overlap traces will identify critical-path limits.
- Evidence and limitations recorded in `docs/native-stage-evidence.md`.

## Recovery after interruption

- Session 87969 no longer exists. `native-full-v1` contains completed per-photo records for all 24 Kodak images plus the first CLIC image; it has no final report. Historical files remain unchanged.
- Root cause: experiment metadata and aggregate report were emitted only after the complete 32-image loop. The interrupted process left valid per-photo rows but no final provenance guard.
- Added fixed dataset selection and early `run.json` metadata. Two tests use actual manifests to protect complete Kodak and preselected CLIC split boundaries.
- Added an analysis audit that validates actual saved files, checksums, dimensions, six rotating rounds, five samples per control per round, 30-sample summaries and recorded exact-output counts. Four regression tests use a real completed Kodak record and deliberate corruption of its metadata.
- Recovered Kodak analysis: `results/native-kodak-recovered-v1.json`. All 2160 timed checks are recorded exact. Held-out native serial speedup 1.044196×; native-overlap 1.051730× (4.918574% lower latency); overlap adds 1.007216× over native serial. Marked provisional: interrupted source run lacks its final provenance guard.
- Separate complete CLIC run started: session 10784, `results/native-clic-v1`, all eight fixed native-resolution photographs, 10 warm-ups and 30 timed decodes per control. First photograph completed exactly.
- No adaptive-stream method is implemented or claimed. Strong serial controls expose limited entropy-only full-model headroom; finish native-resolution evidence before selecting the next bottleneck.

- CLIC session 10784 completed successfully: all eight fixed native-resolution photographs, 720 exact timed outputs, held-out native-overlap speedup 1.049510× (4.717476% lower latency), versus native serial 1.037318×. Report and analysis saved without overwriting earlier results.
- Independent review completed and identified two P2 provenance gaps. Fixed analysis report-existence inference with metadata/snapshot/report consistency checks; fixed CPU-study omission of actual reference native binary/build identity. Added regression checks observed failing before changes. Source-file hashes are now also checked when loading the stage corpus.
- All stream-count/worker configurations now rotate together, removing ascending stream-count timing bias. Corrected study v3 is running in session 43226.
- Current unit suite: 24 passing tests. Preserved original/overlap guards pass.

## Current gate outcome

- CPU v3 completed with all source/native guards passed. Binary selected again; held-out main entropy speedup 3.919518×. All seven stream/worker configurations occupy each timing position five times (35 samples); aggregate held-out 2/4/8-stream ratios versus independently restarted one-stream stages are 1.617579× / 2.099677× / 1.772493×. Eight streams regress versus four. Exact measured sources archived beside the report.
- Independent narrow review confirms both P2 findings resolved, with no new P1/P2 findings. Native bounds, bypass, GIL and parallel slicing had no identified concrete defect in review.
- Fixed-development block diagnostics completed exactly for Kodak 01 and CLIC zugr-108. Stage-3 prior spans 57.18/549.08 ms; synthesis spans 73.19/578.28 ms. These are instrumented GPU annotation unions, not clean latency claims.
- Found and corrected a real profiler-analysis bug: auxiliary cuDNN streams duplicated synthesis annotation IDs. Preserve raw traces and initial summary; use `results/native-blocks-analysis-v2.json`, which unions intervals and counts unique calls. Added an actual-trace regression test; observed missing-helper failure before implementing corrected analysis.
- Ruling: defer entropy-stream allocator implementation. Strong serial control leaves small full-model gains; prioritize measured GPU stage-3 prior and synthesis regions before committing project time to a new bitstream. This does not claim the allocator hypothesis is formally disproven.
- Unit suite now passes 25 tests. Final full integration is running in session 71766. No model/checkpoint or preserved baseline/overlap changes.
- Research remains incomplete: no adaptive allocator, no independent-session confirmation of final results, and no claimed new research method. New measurements establish stronger controls and identify the next bottleneck.

- Final verification: 25 unit checks passed; all 14 required real-photograph integration groups passed in 100.552 seconds with no skips. Both preserved manifests, all captured real-workload/source-file hashes, and CLIC metadata/snapshots/final report were verified again. No benchmark process remains active.

## Baseline preparation and integration review

The user requested review and baseline preparation, explicitly deferring coding. The current code is real decoder integration inside research runners, but the project root has no Git history and ordinary use lacks a dedicated file-to-file codec boundary. Several tests require ignored local artifacts, and the native runtime default/dedicated integration class use LUT while selected benchmark controls explicitly use binary. These gaps are documented rather than silently changed.

Prepared `docs/PROJECT_BASELINE.md` and `docs/NEXT_INTEGRATION.md`, plus a source/evidence checkpoint inventory. Read-only artifact audits passed; no application, decoder or test code changed, and no tests/GPU benchmarks were rerun. Next implementation should promote existing behavior through one shared runtime before another GPU research variant.
