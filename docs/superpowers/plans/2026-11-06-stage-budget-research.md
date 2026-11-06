# Critical-Path Stream Research Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Preserve existing modules; add separate research components.

**Goal:** Establish real-stage feasibility and then test a constrained stage-allocation hypothesis against optimized serial and fixed-parallel controls.

**Architecture:** Freeze working baselines, capture real decoded stage arrays from existing saved files, build a separate native decoder/control backend, and calibrate a stage-aware policy. Gate end-to-end allocation on measured headroom rather than assuming parallelism helps.

**Tech Stack:** Existing Python/PyTorch/NumPy/pybind11 environment; C++17 and OpenMP if supported. No hosted service, retraining or checkpoint change.

**Spec:** `docs/superpowers/specs/2026-11-06-stage-budget-research-design.md`

## Global Constraints

- Both preserved-reference manifests and the clean upstream checkout must pass hash checks.
- Real saved photograph bitstreams and actual symbols/indices only; no synthetic performance corpus.
- Train/calibrate on development images only; report optimized serial controls and complete-file overhead.
- No novelty claim from generic parallel streams, stream signaling, load balancing or CPU/GPU pipelining.

## Review Focus

- CDF threshold ties, tail/bypass symbols and complete stream consumption must preserve exact integers.
- Native parallel regions must release the GIL and avoid Python APIs, shared mutable decoder state or overlapping outputs.
- Stream boundaries and allocation metadata must be decoder-available and counted.
- CPU-only microbenchmarks cannot stand in for full decoder latency or GPU critical-path gains.
- An allocator must not beat only a weak native CDF implementation or a deliberately slow control.

### Task 1: Freeze and capture actual stage workloads

**Files:** `docs/overlap-reference.json`, `hpcm_bench/stage_corpus.py`, `docs/hpcm-stage-manifest.json`.

**Produces:** `data/hpcm-stages-v1/tables.npz` and per-photo `.npz` files containing the 12 actual symbol/index vectors, with immutable provenance and split metadata.

- [x] Verify preserved references and checkpoint; extract from actual saved `.hpcm` files using the unchanged decoder.
- [x] Run capture on real Kodak files with exact audits; verify corpus hashes and stage sizes against the original file decode.

### Task 2: Native coder controls and real-data feasibility

**Files:** `native/stage_ans.cpp`, `scripts/build_stage_ans.py`, `hpcm_bench/stage_study.py`, `tests/integration/test_stage_ans.py`.

**Interfaces:** native `CdfTable(cdfs, lengths, offsets, lookup)`; `Decoder(payload).decode(indexes, table)` and `.finished()`; `decode_many(payloads, indexes, counts, table, workers)` returns an ordered int32 vector.

- [x] Write actual-corpus decoding tests first, including tails, exact output, complete consumption, malformed input and worker-count parity; observe missing backend failure.
- [x] Implement bounded native rANS decoding, serial linear/binary/direct-table controls and released-GIL OpenMP stream decoding. Retain upstream provenance/licenses.
- [x] Compile separately in `.runtime/stage-ans/`; measure real stage costs for 1/2/4/8 streams and workers with fixed inputs. Include independent-stream bytes and partition metadata costs.
- [x] Compare headroom against the strongest serial lookup implementation, not just the original linear scan. Save raw stage samples and holdout results.

### Task 3: Gate and deepen the algorithm

- [x] Review real-stage evidence and prior art; decide whether adaptive allocation has meaningful remaining headroom.
- [ ] If it does, specify/implement a byte-budgeted allocator with CPU/GPU join costs and exact saved-file decoding. Freeze calibration before reporting results.
- [ ] If it does not, record the falsification and select the next measured bottleneck; do not manufacture a positive research claim.
- [ ] Add native-resolution reporting photographs, independent repeated sessions and full-pipeline experiments for any selected policy.
- [x] Review correctness and claims independently; keep working code/results untouched.

## Execution state

Proceed inline in the authorized workspace; root Git metadata is empty/protected. Use the adjacent progress ledger. The first gate is evidence, not a promised speedup or publication result. Native feasibility is a real deliverable even if it redirects the proposed allocation method.

## Gate recorded 2026-11-06

Real native-resolution evaluation and reviewed serial/parallel controls are complete. The selected next bottleneck is GPU stage-3 prior prediction and synthesis; see `docs/native-full-evidence.md`. Constrained allocation is deferred because remaining entropy-only full-model headroom is small. No adaptive-method result is claimed. Independent full-model repetitions remain outstanding; the interrupted Kodak records are explicitly provisional.
