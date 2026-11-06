# Exact GPU decoding execution progress

Plan: `2026-11-06-exact-gpu-decoding.md`. Starting revision: `450f586`.

- User authorized execution with parallel agents and tests at important checkpoints rather than after small edits.
- Work stays in the existing `feat/shared-codec-runtime` checkout, preserving local artifact paths and the earlier workspace decision.
- Independent agents own repeat-analysis tooling and shared-path profiling. A third agent prepares the graph patch outside the live source tree so baseline measurements can pin unchanged runtime bytes.
- GPU tests, profiling and measurements run sequentially; no concurrent benchmark load.
- New repeated-session reports require recorded hardware, driver, numerical settings, thread counts, environment, checkpoint and timing protocol. Historical reports lack some of these fields and remain single-session evidence.
- Initial artifact verification: all 334 preserved fixtures match. GPU access requires execution outside the sandbox and is available there.
- Infrastructure checkpoint passed: 48 unit tests in 1.385 seconds and 22 required CUDA integration groups in 266.692 seconds, including the actual eight-image shared-path profiler. Tests were grouped at this checkpoint; no per-edit test loop was used.
- Independent infrastructure review found and resolved two P2 issues: GPU identity now comes from the actual CUDA device UUID rather than ordinal assumptions; repeat analysis requires all 12 encoder audit steps and strict exactness flags plus encode metadata consistent with the actual saved file.
- Direct CUDA metadata verification exposed the actual PyTorch `_CUuuid` representation, which omits NVML's `GPU-` prefix. Canonical UUID normalization now identifies the verified RTX 3070 Laptop GPU; three focused boundary tests pass. This was a metadata-boundary correction and did not change codec execution.
- Checkpoints pending: six baseline sessions; persistent shared-path diagnostic; graph correctness; development candidate gate; final evidence/review.

No new acceleration result is established at this point.
