# HPCM Fusion Overlap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Compare a dependency-preserving fusion-overlap decoder against unchanged HPCM on real photographs and saved compressed files.

**Architecture:** Preserve original baseline code/artifacts by hash. Add a temporary decoder scheduling context and a separate exact-audit/evaluation runner using the same real entropy streams. A minimal research container makes file save/load part of integration.

**Tech Stack:** Existing Python 3.10/PyTorch CUDA environment, upstream HPCM, unittest, Pillow, native rANS, PyTorch Profiler; no new packages.

**Spec:** `docs/superpowers/specs/2026-11-06-hpcm-overlap-design.md`

## Global Constraints

- Preserve the frozen baseline and upstream source; no retraining or context-dependency changes.
- Use all 24 Kodak photographs, fixed development 01–06 / reporting 07–24, plus labeled odd-size real-photo crops.
- Test actual encoding, file save/load, native decoding and exact tensors. No synthetic-image GPU integration or fake decoder results.
- Compare upstream, deferred-serial and fusion-overlap on identical files.
- 10 warm-ups per variant; six rotated rounds of five clean repeats (30 samples per image/variant).
- Explicit integration runs fail on missing hardware/data; unit-only runs are labeled separately.

## Review Focus

- Asynchronous context tensors must be populated before dependent GPU work reads them.
- Overrides and pending state must be restored on failures and repeated decoder calls.
- Corrupt/wrong-checkpoint files must fail before native decoder entry.
- Saved-image dimensions and bitrate denominators must survive odd-size padding/cropping.
- Measurement order, provenance and baseline preservation must prevent misleading speedup reports.

### Task 1: Freeze baseline and establish real data/file fixtures

**Files:** `docs/baseline-reference.json`, `scripts/download_kodak.py`, `docs/kodak-manifest.json`, `hpcm_bench/bitstream.py`.

**Interfaces:** `pack_bitstream(encoded, original_hw, padded_hw, checkpoint_sha256) -> bytes`; `unpack_bitstream(blob, checkpoint_sha256) -> dict` containing strings, shape and dimensions.

- [x] Freeze baseline hashes; download/verify real photographs and save fixed split manifest.
- [x] Write real-photo integration assertions for actual file round trips and rejection of truncation, trailing bytes, wrong checkpoints and invalid geometry; observe missing implementation failure.
- [x] Implement fixed-version research file serialization and bounds checks, with complete-file byte accounting.

### Task 2: Implement exact audited scheduling variants

**Files:** `hpcm_bench/variants.py`, `hpcm_bench/validation.py`, `tests/integration/test_real_decoding.py`; update `tests/test_baseline.py` to remove synthetic GPU integration and dtype-only test.

**Interfaces:** `decoder_variant(model, name, annotate=False)` context; `decode_evidence(model, encoded)` captures symbols/indices/latents/reconstruction; `assert_evidence(expected, actual)` fails on any mismatch.

- [x] Test all variants on actual saved photograph bitstreams and repeat calls; test restoration after an exception. Observe missing variant failure before implementation.
- [x] Implement deferred fusion on the existing CUDA stream and paired serial control. Keep CPU index preparation before fusion submission; restore prior instance attributes exactly.
- [x] Run explicit real-photo CUDA integration with no skips; retain focused unit guards that catch real errors.

### Task 3: Repeated evaluation and honest evidence

**Files:** `hpcm_bench/evaluate.py`, `docs/overlap-evidence.md`, `README.md`, `docs/superpowers/plans/2026-11-06-hpcm-overlap-progress.md`.

- [x] Implement manifest/hash verification, immutable output directories, real file encoding/save/load, repeated exact audits, rotated measurement rounds and separate profiling.
- [x] Use development images for implementation decisions, freeze implementation hashes, then run remaining reporting images. Save raw per-image/per-variant samples, ratios, bytes, memory, provenance and decoded examples.
- [x] Run all 24 images at the specified repeat budget; verify frozen original baseline files.
- [x] Request one independent review; fix material issues with meaningful regression checks and remeasure if required.
- [x] Record actual outcomes and limitations; do not claim success merely because tests or smoke runs pass.

## Workspace and execution

The root .git directory remains empty/protected; use the user-authorized workspace in place and leave Git metadata alone. Implement inline. Track progress in the adjacent progress document rather than pretending commits exist. The user has already authorized this experiment and its real-data verification.
