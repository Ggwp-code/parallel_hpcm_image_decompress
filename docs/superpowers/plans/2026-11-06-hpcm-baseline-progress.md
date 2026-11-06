# Progress — plan: docs/superpowers/plans/2026-11-06-hpcm-baseline.md

- Direction: user approved HPCM execution optimization, preserving trained dependencies.
- Workspace: project directory is authorized; .git exists but is empty. No worktree or commit is available; leave metadata untouched.
- Execution: implement the approved starting milestone inline, with one final independent review. User's go-ahead authorizes setup and baseline work; no repeated design confirmation requested.
- Runtime: system Python 3.14 has no pip. NVIDIA query outside sandbox confirms RTX 3070 Laptop GPU, 8192 MiB, driver 615.78.08.
- Pre-flight: protocol helpers feed the baseline CLI; no conflicting shared interfaces identified.
- Task 1: in progress. Official source downloaded at the intended commit; project-local Python setup started.
- Ruling: use a minimal modern compatible inference environment, rather than the upstream all-purpose requirements export, which includes unrelated frameworks and an old nightly Torch. Record actual versions and verify exact round trips; paper runtime reproduction is not claimed.

- Ruling: pin source revision d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36 (2025-09-09), compatible with the author-released checkpoint. The 2026-01-16 DataParallel fix changed an unregistered list of identity parameters to ParameterList, introducing ten state keys absent from the checkpoint. Keep strict loading, avoid adding invented weights, and retain the original single-GPU model implementation. The native coder sources are unchanged between these revisions.

- Task 1: complete. Local Python 3.10.22, Torch 2.5.1+cu124 and minimal pinned dependencies installed; upstream entropy extensions compiled with GCC 16.2.1, -O3, outside reference source. Protocol tests pass.
- Task 2: complete. Actual Kodak image smoke and 10-warm-up/30-repeat baseline pass exact residual, table-index, latent and reconstruction checks. Baseline median 173.176468 ms, p95 174.0270417 ms; raw report and separate trace in results/baseline/.
- Task 3: complete. README contains reproduction commands; docs/baseline-evidence.md records scope, metrics, profile interpretation and limitations. Full suite with CUDA integration: 11 passed, no skips.
- Review: native coder provenance finding fixed via test_native_build_identity_cannot_follow_a_replaced_binary, observed RED then GREEN. Reports record actual loaded .so hashes and verify optional matching build metadata. Full suite green afterward. No deferred minor findings.
- Review limitations resolved by actual evidence: real checkpoint loading, native compile, CUDA parity and performance were not judged by the static reviewer; the subsequent real GPU runs and full suite establish the first milestone on this machine only.
- First milestone stop condition met. Next work is a separate scheduling experiment selected from the measured trace. Context fusion is a smaller GPU branch than synthesis and fine-scale probability prediction, so do not assume a large speedup.
