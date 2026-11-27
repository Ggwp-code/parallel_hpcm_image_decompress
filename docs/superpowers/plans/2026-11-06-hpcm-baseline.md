# HPCM Baseline and Dependency Profiling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Run one pretrained HPCM-Base real-bitstream round trip on the laptop GPU, prove exact correctness, and save clean timings plus a separate dependency profile.

**Architecture:** Keep a pinned, unmodified upstream checkout. A small local benchmark package owns input handling, correctness auditing, timing, and artifact metadata. Profile the existing decoder before selecting an execution optimization.

**Tech Stack:** Python 3.10, PyTorch 2.5.1 CUDA 12.4, NumPy, SciPy, Pillow, einops, pybind11, unittest, PyTorch Profiler.

**Spec:** [Approved project direction and baseline design](../specs/2026-11-06-neural-compression-design.md)

## Global Constraints

- Pin upstream commit `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36`; leave reference source unchanged.
- One HPCM-Base MSE lambda 0.0067 checkpoint; strict tensor-only loading.
- Scale-table bounds 0.12 to 64, 60 entries; batch size one; symmetric zero padding to multiples of 256.
- Default to 10 warm-ups and 30 measured runs; label shorter runs as smoke evidence.
- Exact residual symbols, table indices, latents, and reconstruction must agree.
- Synchronize CUDA at full-timer boundaries; exclude instrumentation and profiling from clean latency measurements.
- Report payload bitrate explicitly; no complete-container or acceleration claim at this milestone.
- Local environment only; no full-codec training or reference-model changes.

## Review Focus

- Odd image dimensions: symmetric padding/cropping must preserve original dimensions and the bitrate denominator.
- Warm-up and profiling contamination: only requested clean decoder samples enter latency summaries.
- Codec mismatches: a changed residual or probability index must abort the run rather than yield a success report.
- Reference provenance: a dirty or different upstream revision must be rejected.
- Empty, invalid, or nonfinite timing samples must not produce plausible benchmark summaries.

## Files

- `hpcm_bench/protocol.py`: file hashes, clean latency summaries, upstream provenance checks.
- `hpcm_bench/baseline.py`: CUDA benchmark CLI, exact audit, input padding, separate profile.
- `tests/test_protocol.py`, `tests/test_baseline.py`: numerical/provenance/input/audit checks; real CUDA integration where available.
- `requirements-hpcm.txt`: minimal pinned inference/build dependencies, with Torch installation documented separately.
- `README.md`: setup and reproduction commands, scope, measured status.
- `docs/superpowers/plans/2026-11-06-hpcm-baseline-progress.md`: durable progress and deviations.
- Ignored `third_party/`, `.venv/`, `.runtime/`, `.cache/`, `checkpoints/`, `data/`, and `results/`: external/runtime artifacts.

### Task 1: Establish the pinned runtime and measurement protocol

**Interfaces:** `summarize_ms(samples: list[float]) -> dict`, `sha256_file(path: Path) -> str`, `verify_upstream(path: Path) -> str`.

- [x] Add behavioral tests: `[1,2,3,4,100]` has median 3 and linearly interpolated p95 80.8; empty/nonfinite/negative samples fail; modified or wrong-revision source is rejected.
- [x] Run `python -m unittest discover -s tests -v`; observe missing implementation failures.
- [x] Implement protocol helpers, ignored artifact paths, and pinned minimal requirements.
- [x] Build a local Python environment, install inference dependencies, pin official source, and compile the native entropy coder.
- [x] Run protocol tests and verify native modules import.

### Task 2: Implement and exercise the real decoder benchmark

**Consumes:** Task 1 helpers and upstream `HPCM.compress`, `decompress`, `forward`, `compress_symbols`, `decompress_symbols`.

**Produces:** `python -m hpcm_bench.baseline --image PATH --checkpoint PATH --upstream PATH --output PATH [--warmup N --repeats N --profile]`; JSON report and optional trace/profile table.

- [x] Add tests for odd-sized RGB input padding/cropping and exact audit rejection of mismatched symbols/indices; gate CUDA tests explicitly when no usable device is present.
- [x] Run the new tests before implementation.
- [x] Implement strict checkpoint loading, reference forward/compress/decompress auditing, clean timing, and separate annotated profiling. Use an actual encoder/decoder round trip, not likelihood estimates.
- [x] Download the author-linked checkpoint and one development image; record their hashes.
- [x] Run the CUDA tests and a 2-warm-up/5-repeat smoke benchmark; inspect the actual correctness and sample records.
- [x] Run the default 10-warm-up/30-repeat baseline with a separate profile once the smoke result passes.

### Task 3: Document and review the baseline evidence

- [x] Write tested setup/reproduction commands and summarize actual artifacts without claiming a speedup.
- [x] Run `python -m unittest discover -s tests -v` and the CUDA test subset in the configured environment.
- [x] Request one fresh review of the first-milestone implementation; fix correctness or measurement issues and rerun affected checks.
- [x] Update this plan's checkboxes and progress ledger with evidence and any remaining blockers. Do not manufacture Git commits in the empty protected .git directory.

## Later project work

The next plan uses the measured trace to select one overlap strategy, compares it against both the original and an ordinarily optimized baseline, and validates repeated workload measurements. Native stream sharding and dependency-changing model experiments remain conditional scope. This implementation plan ends at the first milestone.
