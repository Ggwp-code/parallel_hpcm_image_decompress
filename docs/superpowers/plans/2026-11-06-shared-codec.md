# Shared Codec Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline. User approved starting the prepared integration contract.

**Goal:** Provide a usable file-to-file codec and make real-data validation/evaluation consume its runtime.

**Architecture:** Add a thin `hpcm_codec` package around preserved model/container helpers and the existing native wrapper. One session owns fixed checkpoint validation, binary tables, operation serialization, file handling and backend selection. Evaluation calls its actual decode API; datasets and historical artifact checks remain evaluation concerns.

**Tech Stack:** Existing Python 3.10, PyTorch 2.5.1+cu124, Pillow/NumPy, compiled original and stage coders; setuptools editable CLI. No new dependency or training.

**Spec:** `docs/NEXT_INTEGRATION.md`

## Global Constraints

- Preserve both historical source/result manifests and baseline tag `baseline/hpcm-foundation-2026-11-06`.
- Fixed checkpoint digest `72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379`; unchanged upstream pin and HPCMB001 format.
- Three explicit backends: upstream, native-serial and native-overlap, with binary lookup for both native cases. Default native-overlap.
- Exactness is parity with original lossy decoding, not the original photograph. PNG uses clamp, multiply by 255, round-to-nearest-even, uint8 RGB.
- Real Kodak 24 and selected native CLIC 8 are required. No fake image/decoder output or skipped prerequisites.
- One active model operation per process; prepared state reused. Full operation timings and synchronized decoder-only timings are distinct.

## Review Focus

- Fresh process and relocated package without results/data/docs must decode using only declared model/native artifacts.
- Wrong checkpoint, damaged stream, invalid backend and existing output must fail without overwriting user files.
- Native wrapper and operation lock must restore after a real decode interruption.
- Audits must traverse the same backend/runtime as actual decode and retain all 12 symbol/index vectors, latent and reconstruction.
- Historical evidence must remain usable after adding source packages; new reports identify the entire shared runtime and source revision.

## Task 1: Runtime and ordinary file commands

**Files:** create `hpcm_codec/{__init__,session,__main__}.py`, `pyproject.toml`, `tests/integration/test_codec_session.py`; modify `hpcm_bench/native_runtime.py` only to accept an explicitly loaded native backend.

**Interfaces:** `CodecPaths` carries upstream/checkpoint/reference_native/stage_native paths. `CodecSession(paths=None, backend='native-overlap')` prepares the fixed model and binary tables. `encode_file(source, output)` saves a container and returns metadata. `decode(blob, backend=None, audit=False)` returns an image result with optional actual evidence. `decode_file(source, output, backend=None)` saves PNG and returns operation/decode timings. CLI: `hpcm-codec encode|decode INPUT OUTPUT` with optional artifact paths/backend.

- [ ] Write actual-file tests first: 32-photo parity through the session, external odd JPEG, fresh minimal-package CLI decode, corruption/checkpoint rejection, no overwrite and real failure restoration. Observe failure because the public path is absent.
- [ ] Implement the shared session with explicit digest/config, binary backend injection, safe exclusive outputs and serialized scoped native/overlap use. Reuse preserved helpers, not a second codec.
- [ ] Add editable CLI packaging; run the new real-file integration tests and existing focused guards. Verify executable outside repository.
- [ ] Commit the usable codec behavior and its tests as one feature revision.

## Task 2: Declared artifacts and shared evaluation

**Files:** create `scripts/restore_baseline.py` and a focused real-archive restoration test; modify `hpcm_bench/native_evaluate.py`, documentation and only necessary analysis snapshot handling.

**Interfaces:** restore script consumes the tracked foundation inventory and SHA-verified local evidence archive, restores missing exact files, refuses differing existing files/symlink escapes, and supports verify-only. Evaluator consumes `CodecSession.decode` and `encode_file`, includes parsing/dispatch in timers, retains three controls/rotated rounds, saves early provenance and source snapshots of both packages.

- [ ] Write and observe failing archive restoration/no-overwrite checks against the actual saved bundle.
- [ ] Implement restoration and document prerequisites; do not restore source over current revisions.
- [ ] Adapt evaluation to invoke the public codec API for audits, encoding and every measured decode. Select binary explicitly; retain optional historical selection-study identity without requiring a study for ordinary usage.
- [ ] Verify report analysis accepts namespaced source snapshots while preserving historical snapshot validation.
- [ ] Commit the evaluator/fixture integration as a focused revision.

## Task 3: Release proof and review

- [ ] Run all unit guards and the complete required real-photograph suite. Record exact commands and actual outcomes.
- [ ] Run new full Kodak and native CLIC sessions on the integrated runtime, 10 warm-ups and 30 timed decodes per control per photo with exact checks. Preserve raw evidence and interrupted-run limitations.
- [ ] Perform one fresh-context review of the whole change, fix material issues with regressions, then run only checks justified by changes.
- [ ] Record evidence, source commits, CLI usage and remaining research limits. No remote push or new novelty claim.

## Execution ledger and rulings

See `2026-11-06-shared-codec-progress.md`. Work proceeds on `feat/shared-codec-runtime` in the user's existing workspace. Ruling: preserve existing artifact paths and active IDE checkout instead of creating an additional worktree; tagged main baseline provides source rollback. Baseline unit suite passed 25 checks before changes. Public session is implemented inline; one final independent review is required.
