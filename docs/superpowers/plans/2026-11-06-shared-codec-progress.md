# SDD ledger — plan: docs/superpowers/plans/2026-11-06-shared-codec.md

- Spec approved by user: start the changes in NEXT_INTEGRATION.md.
- Source baseline: b556b996a6509b200c3c7bc4723d067dfd7bcb2f, baseline/hpcm-foundation-2026-11-06.
- Feature branch: feat/shared-codec-runtime; baseline main remains unchanged.
- Baseline verification: 25 unit checks passed before edits.
- Pre-flight: Task 1 produces CodecSession.decode/encode_file, which Task 2's evaluator calls. NativeRuntime gains only extension injection; original coder and overlap methods stay preserved. Audit mode invokes the existing actual evidence capture under the same backend context. Task 2's report namespace handling must preserve legacy source snapshots.
- Ruling: operate in the current feature checkout because runtime assets and active IDE paths are rooted here. No additional worktree or artifact copy; user authorization is to execute the prepared integration.
- Task 1: in progress. Tests first, real images and saved files, no decoder mocks.

## Task 1: runtime and ordinary commands

- RED: external real-JPEG encode CLI failed because hpcm_codec did not exist; session setup failed for the same missing public API.
- Implemented hpcm_codec.CodecSession, explicit artifact paths, fixed checkpoint digest, binary native injection, existing HPCMB001 files, audit mode, scoped backend activation and one-operation gate.
- File commands save compressed files/PNG, refuse overwrite, report setup/full operation/synchronized decode separately, and expose upstream/native-serial/native-overlap.
- Installed editable hpcm-codec 0.1.0 with no dependency changes or network fetches.
- GREEN: five public acceptance groups passed in 91.879 seconds. They exercise all 24 Kodak and eight native CLIC files, exact 12-step/index/latent/tensor parity across three backends, saved PNG pixels, corruption/profile checks, interrupted real decode and file protection.
- External JPEG test uses a real photograph crop with odd dimensions, deletes the source, then decodes in a fresh process from copied packages containing no docs/data/results. Artifact locations are explicit; the decoded pixels match original HPCM.
- Existing 25 unit checks and both preserved reference manifests pass.
- No benchmark result is inferred from these tests. Task 2 will route the evaluator through this public path and add verified artifact restoration.

- Task 1: complete, commit 97be87f.

## Task 2: artifacts and evaluation

- RED: actual archive restoration failed because the command did not exist. Actual-source namespaced snapshot verification failed under the legacy flat-only analyzer.
- GREEN: restore script restored all 334 actual archived files into a fresh root, verified them, rejected a changed real compressed file without overwrite, and rejected a symlink outside the root.
- Evaluator now uses public encode_file and decode for ordinary files, audit mode and all timed controls. Header parsing/gating/context dispatch are included. It records the exact source commit, refuses uncommitted runtime source, and snapshots both source packages. Study selection is optional; binary is a declared runtime configuration.
- Historical flat snapshots remain supported. New namespaced snapshots are verified against metadata. Existing artifact/result directories remain untouched.
- Current unit suite: 28 passing checks, including restoration and actual-source relocation. Independent whole-change review is running before release benchmarks.

## Review fix: malformed original-coder payloads

- Whole-change review found the preserved upstream native decoder reads unbounded payload memory. A checksum-valid container alone does not prove valid entropy streams.
- RED reproduced through isolated actual-photo CLI children: original main streams truncated to both 1 and 8 bytes, with recomputed valid container checksums, incorrectly returned success and wrote PNGs.
- Fix: all session modes prepare the bounded binary backend. A new immutable file is fully decoded/validated by that backend before it reaches the preserved upstream coder. Only one successful file identity is cached; no reconstructed output is cached. Failed preflight never reaches upstream. Original source remains untouched.
- Initial upstream file latency includes bounded preflight; repeated upstream calls still execute full original decoding. The evaluator warms up this file validation before measuring, and metadata explicitly records the policy. Native serial/overlap behavior is unchanged.
- Ruling: upstream mode also requires the bounded stage coder. This changes the earlier implementation-only dependency note, not the user contract; it provides useful malformed-file rejection without rewriting preserved source or adding per-step validation overhead to clean reference timing.
- Earlier complete 19-group integration passed before this review fix; final 20-group suite will be rerun after the targeted regression passes. Do not treat the earlier pass as final post-fix proof.

- Targeted malformed-stream regression passed in 6.990 seconds after the fix. Independent review confirmed the safeguard and found no further P1/P2 issues.
- Final post-fix suite passed: 28 unit checks and all 20 required real-photograph integration groups, 205.837 seconds, no skips. This supersedes the earlier pre-fix 19-group run.
- Fixture verification confirms all 334 archived files and both preserved source/result manifests unchanged.
- Task 2: complete, ready to record. Task 3 release measurements are next; the evaluator requires committed runtime source before clean timing.
