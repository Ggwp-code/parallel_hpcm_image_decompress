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
