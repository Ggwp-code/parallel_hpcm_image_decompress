# Exact GPU Decoding Feasibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether a bounded synthesis CUDA Graph control improves complete HPCM decoding reproducibly while preserving exact outputs and the existing file format.

**Architecture:** Keep `CodecSession` as the only public decode path. First reproduce its controls and profile its GPU regions; then add one explicitly selected synthesis execution control inside the existing operation gate. Extend the current evaluator and analyzer rather than creating a second benchmark implementation; preserve historical schemas and results.

**Tech Stack:** Existing Python 3.10, PyTorch 2.5.1+cu124, CUDA, NumPy, Pillow, unittest, and the existing reference/binary native coders. No dependency upgrade, retraining, mixed precision, or new bitstream.

**Spec:** `docs/NEXT_INTEGRATION.md` (Research boundary and release gates); `docs/superpowers/specs/2026-11-06-stage-budget-research-design.md` (preservation and validation requirements). The gate decision in `docs/native-full-evidence.md` defers the allocator and redirects investigation to GPU work. The user approved starting this sequence with parallel agents and tests grouped at important checkpoints.

## Global Constraints

- Preserve every source/artifact named by `docs/baseline-reference.json` and `docs/overlap-reference.json`; use new result directories with exclusive creation.
- Fixed checkpoint SHA256: `72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379`; upstream commit: `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36`.
- Preserve HPCMB001, RGB conversion, symmetric padding to multiples of 256, cropping, pretrained dependencies, and PNG rounding semantics.
- Keep the 24 real Kodak photographs with IDs 01–06 for development and 07–24 for reporting. Keep the existing first eight native-resolution CLIC manifest entries, with two development and six reporting photographs.
- Exact probability indices, integer residuals, main latents, reconstruction, file integrity, and fresh-decoder operation remain mandatory.
- `.venv/bin/python -m unittest discover -s tests/integration -v` must fail on missing prerequisites; never replace actual decode results with mocks or skip to green.
- Measure the public decoder with synchronization, parsing, dispatch, graph input copies and output ownership costs included. Keep profiling, setup, encoding and file I/O separate and explicitly reported.
- Keep one active operation per process. Existing backends and default eager execution retain their behavior; graph execution is opt-in.
- Repeat independent sessions and rotated same-session controls. Preserve raw samples, profile metadata, code/native hashes, and uncertainty rather than inferring a speedup from microbenchmarks.

## Review Focus

- A returned CUDA tensor must retain its pixels after another graph replay or shape change; test retained outputs on different real photographs (Task 3).
- Landscape, portrait, odd-size crops and native CLIC shapes must not reuse an incompatible graph or accumulate an unbounded cache (Task 3).
- Exceptions during capture/decode must restore `g_s.forward`, native factories, and the operation gate; preserve usable eager decoding (Task 3).
- Profile annotations and audit hooks must observe actual work without changing exact output or being confused with clean timing (Tasks 2–3).
- Incomplete, duplicate, mixed-revision or candidate-free measurements must not become repeated-session candidate evidence (Tasks 1 and 4).

---

## Current state and proposed decisions

The review at `450f586` passed 28 unit tests and 20 real-photo integration groups; all 334 archived baseline fixtures and the checkpoint matched. The integrated saved runs contain 2,880 exact timed outputs. These are existing results, not new execution of this plan.

Reporting-set native-overlap speedups in the integrated session are 1.05039× on Kodak and 1.04711× on CLIC versus upstream. Its incremental gain over native serial is approximately 0.8–0.9%. This supports investigating GPU work before adding an entropy-stream format.

Existing development traces locate large stage-3 prior and synthesis regions. They cover only two development images and are instrumented interval unions; their durations are neither additive costs nor a promised speedup.

The user selected **faster exact decoding** as the next priority. The following are proposed engineering decisions for review:

1. Establish three fresh baseline sessions per dataset, then test one synthesis-only graph control. Three sessions are a minimum reproducibility check, not a population-level confidence claim.
2. Start with `g_s` because it runs once after entropy decoding and has a narrow tensor interface. Stage-3 prediction runs six times with changing inputs and affects later entropy indices; defer its optimization until this first gate finishes.
3. Prefer graph replay as the first generic control. Compilation and layout/convolution changes can alter numerical execution; they require their own exactness experiments. Do not run an open-ended optimization grid.
4. Keep at most one graph shape per session. On a new shape, synchronize and retire the previous graph before capture. Report capture costs and repeated mixed-shape costs separately.
5. For promotion, require at least **2% geometric-mean latency reduction against eager native-overlap on each dataset in every one of three reporting sessions**, with no image's median regression exceeding **5%** in any session. These are proposed practical thresholds, not prior results or statistical significance. Report every per-image regression even below 5%.

PyTorch documents graph replay's fixed-address requirements, warm-up on a side stream and long-lived graph tensors. Those requirements motivate explicit input copies and output ownership. See the version-matched [CUDA Graph documentation](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/cuda.rst). Exactness remains empirical: mathematically equivalent floating-point execution need not be bitwise identical ([PyTorch numerical accuracy](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst)).

## File map

| File | Responsibility |
| --- | --- |
| `scripts/analyze_codec_repeats.py` (new) | Validate multiple complete sessions and summarize per-session ratios without pooling inner timing samples as independent sessions. |
| `tests/test_codec_repeats.py` (new) | Reject duplicated, partial and incompatible actual measurement records. |
| `scripts/profile_codec_blocks.py` (new) | Profile all eight fixed development photographs through `CodecSession.decode`. |
| `tests/integration/test_codec_profile.py` (new) | Verify actual shared-path tracing and failure on reporting-data selection. |
| `hpcm_codec/gpu_execution.py` (new) | Own a single synthesis graph, static input/output storage, replay and scoped forward override. |
| `hpcm_codec/session.py`, `hpcm_codec/__main__.py` | Add explicit execution selection inside the gate and expose it only for decoding. |
| `tests/integration/test_gpu_execution.py` (new) | Actual-file parity, output lifetime, geometry, process isolation and recovery. |
| `hpcm_bench/native_evaluate.py`, `hpcm_bench/native_analysis.py` | Add the opt-in fourth control and validate its balanced protocol while retaining historical three-control support. |
| `tests/test_native_evaluate.py`, `tests/test_native_analysis.py` | Protect protocol/schema compatibility and reject corrupted actual candidate records. |
| `docs/exact-gpu-evidence.md` (new), `docs/CODEC_USAGE.md`, `docs/NEXT_INTEGRATION.md` | Record the gate outcome, measured limits and any supported opt-in use. |

Never edit the pinned upstream, `baseline.py`, `protocol.py`, `variants.py`, `validation.py`, `bitstream.py`, or historical results to implement this plan. Reuse their interfaces.

### Task 1: Establish reproducible integrated controls

**Files:** Create `scripts/analyze_codec_repeats.py`, `tests/test_codec_repeats.py` and `docs/exact-gpu-evidence.md`.

**Interfaces:**
- Consumes `hpcm_bench.native_analysis.analyze(run: Path, dataset: str) -> dict` and each run's `run.json`/`report.json`.
- Produces `summarize_sessions(runs: list[Path], dataset: str) -> dict` with `sessions`, `session_ratios`, and `summary_by_split`. Each summary reports median/min/max of the per-session geometric-mean ratios, plus per-image regressions. No confidence interval from three sessions.
- CLI: `.venv/bin/python scripts/analyze_codec_repeats.py --dataset kodak --runs RUN1 RUN2 RUN3 --output NEW.json`. Output creation is exclusive.
- A session identity consists of its completed report digest and resolved directory; both must be unique. Require at least three sessions with matching source revision, source digests, manifests, checkpoint/native identities, runtime versions, hardware, lookup, thread/environment settings and timing protocol. Wall-clock times and observed GPU temperature may differ and must remain visible.

- [ ] **Step 1: Write guards against misleading aggregation using the existing actual Kodak run.** In `tests/test_codec_repeats.py`, assert `summarize_sessions([run, run, run], 'kodak')` raises `ValueError` matching `duplicate`; a temporary copy with `report.json` absent raises `ValueError` matching `complete`; a copy with altered `source_revision` raises `ValueError` matching `identity`. Copies of actual evidence are rejection fixtures, never independent measurements. Implement validation in that order so errors identify the relevant condition.
- [ ] **Step 2: Run `.venv/bin/python -m unittest discover -s tests -p test_codec_repeats.py -v`.** Expect failure because the summarizer is absent.
- [ ] **Step 3: Implement the summarizer and CLI with the interface above.** Delegate each run's internal checks to the existing analyzer. Aggregate paired per-image ratios within each session first; keep development/reporting and Kodak/CLIC separate. Do not compare absolute medians from different sessions as paired observations.
- [ ] **Step 4: Run the focused test command; require all guards to pass.** Commit the implementation and tests before starting measurements: `git add scripts/analyze_codec_repeats.py tests/test_codec_repeats.py` then `git commit -m "feat: validate repeated codec measurement sessions"`.
- [ ] **Step 5: Verify prerequisites with `scripts/restore_baseline.py --verify-only` and run both documented unit/integration commands.** Verify the checkpoint against the baseline using `verify_checkpoint`; record actual source, GPU/driver and software versions. CUDA access failure is a prerequisite failure, not a code regression or skip.
- [ ] **Step 6: Run three fresh processes per dataset, sequentially, before changing runtime sources.** For each suffix `s1`, `s2`, `s3`, run `env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --dataset kodak --output results/exact-gpu-baseline-kodak-s1` and the analogous CLIC command with its own suffix. These retain 10 warm-ups and 30 measured decodes per backend/photo. Use separate measurement windows, record competing load/power conditions, and never run two GPU experiments concurrently. Existing directories require a new series name.
- [ ] **Step 7: Analyze the three actual runs per dataset.** Require completed provenance and all real-file checks; document variation and every regression in `docs/exact-gpu-evidence.md`. If controls are unstable, investigate the environment before candidate timing. Commit the evidence document with `docs: record repeated integrated decoder controls`.

### Task 2: Profile the current shared path on development data

**Files:** Create `scripts/profile_codec_blocks.py` and `tests/integration/test_codec_profile.py`; reuse `scripts/profile_native_blocks.py:summarize_regions` without changing historical traces.

**Interfaces:**
- `profile_development(kodak_run: Path, clic_run: Path, output: Path) -> dict` validates both source runs, selects precisely six Kodak plus two CLIC development entries, and profiles their saved files through `CodecSession.decode(blob, backend='native-overlap')`.
- CLI flags: `--kodak-run`, `--clic-run`, `--output`, all required. No arbitrary reporting-image selector.
- Returns/writes `report.json` with `scope='instrumented development diagnostic'`, source/file/trace hashes, original and padded dimensions, actual 12-step audit status, and `regions` from `summarize_regions`. Preserve CPU/CUDA raw traces.

- [ ] **Step 1: Write an integration test that invokes the new profiler against actual completed integrated runs.** Assert `{row['image'] for row in report['images']}` equals the eight manifest development paths; every row has `regions['hpcm.g_s']['calls'] == 1`, `regions['hpcm.y_spatial_prior_s3']['calls'] == 6`, and `exact_evidence is True`. For a copied source record relabeled as reporting, assert validation raises before profiling. Do not manufacture events or decoder output.
- [ ] **Step 2: Run `.venv/bin/python -m unittest discover -s tests/integration -p test_codec_profile.py -v`.** Expect the missing profiler to fail.
- [ ] **Step 3: Implement the diagnostic.** Call the public upstream audit and native-overlap audit outside profiling and compare with `assert_evidence`. Warm each real file ten times; profile one public decode using module hooks for the two target regions and a complete-decode annotation; compare its result exactly afterward. Do not layer another native/overlap context around the session or count auxiliary CUDA streams as independent module calls.
- [ ] **Step 4: Run the focused integration test and existing `test_native_profile.py` guard.** Require exactness and actual region events, then commit with `feat: profile GPU regions through the shared codec`.
- [ ] **Step 5: Save a new diagnostic with the CLI and record which target kernels dominate.** Distinguish kernel duration, GPU annotation unions and CPU launch gaps. The graph candidate tests launch overhead; it does not assume that graph replay accelerates convolution arithmetic. Continue to Task 3 as a bounded control, with no further candidate search in this milestone.

### Task 3: Add one opt-in synthesis graph control with real-file proof

**Files:** Create `hpcm_codec/gpu_execution.py`, `tests/integration/test_gpu_execution.py`; modify `hpcm_codec/session.py:128` and `:167`, `hpcm_codec/__main__.py`, and `docs/CODEC_USAGE.md`.

**Interfaces:**
- `SynthesisGraphControl(module: torch.nn.Module)` binds to one session's `model.g_s`; `activate() -> ContextManager[None]` temporarily replaces only its `forward`; `reset() -> None` synchronizes/releases its cached graph; `stats() -> dict` reports `captures`, `replays`, `cached_shapes` (0 or 1), and cumulative synchronized `capture_ms`.
- `CodecSession.decode(blob, *, backend=None, audit=False, execution='eager') -> DecodedImage` and `decode_file(source, output, *, backend=None, execution='eager') -> dict` accept exactly `eager` and `synthesis-graph`. Require `native-overlap` for `synthesis-graph`; reject other combinations before decoding. Instantiate the graph control lazily inside `_operation()`.
- `CodecSession.execution_stats() -> dict` exposes the graph statistics, initially all zero. Decode-file metadata records the requested execution and before/after capture-count/time deltas; first capture stays inside `decode_ms`/`operation_ms`.
- CLI `decode --execution {eager,synthesis-graph}` defaults to eager; encoding has no execution flag and always uses the unchanged encoder.

- [ ] **Step 1: Add actual-file tests for every Kodak and selected native CLIC image.** Each case loads the real source, encodes with `encode_file`, saves/reads the container and calls both upstream and graph execution with `audit=True`. Assertions: `assert_evidence(reference.evidence, actual.evidence)` succeeds, `torch.equal(reference.image, actual.image)` is true, and saved PNG pixels match the reference conversion. Check that `replays` increases on a repeated file; passing by eager fallback is forbidden.
- [ ] **Step 2: Add targeted ownership/geometry/recovery tests.** Using actual encoded Kodak images of the same shape, retain the first returned tensor, decode a different image, then assert the retained tensor equals its pre-replay clone and the second equals its own reference. Repeat across a landscape/portrait/native-CLIC/odd-crop/landscape sequence and assert `cached_shapes <= 1` and exact output every time. Inject an exception from a real synthesis submodule hook during preparation, remove it, and assert the original forward/factory identities are restored and eager decoding remains exact. Run capture-failure cases in isolated subprocesses so a CUDA capture error cannot poison unrelated tests. A fresh process must graph-decode a saved odd-crop file after its source photo is deleted. Invalid execution/backend pairs must raise explicitly.
- [ ] **Step 3: Run `.venv/bin/python -m unittest discover -s tests/integration -p test_gpu_execution.py -v`.** Expect failure for the absent execution argument/control, not for missing fixtures.
- [ ] **Step 4: Implement the graph owner and gated dispatch.** Warm `g_s` on real latents on a side stream with explicit stream dependencies, capture its original forward with persistent input/output storage, then copy current inputs and replay. Key by shape/stride/dtype/device; retire the old entry on a key change. Return independent output storage on every invocation: upstream clamps synthesis output in place, and replay must not mutate a previously returned reconstruction. Include copies/clones in normal decoding and timers. Keep capture-error mode `global`; propagate errors, reset invalid graph state, and restore overrides in `finally`. No silent eager fallback, global factory patch beyond the existing gate, or precision changes.
- [ ] **Step 5: Ensure audits still observe the original `g_s` module call.** Override its forward, not the module object or `__call__`, so latent pre-hooks remain active. Audit both first capture and subsequent replay. Profile the graph path only after capture; annotate the public module call without installing Python hooks inside captured kernels.
- [ ] **Step 6: Run the focused tests, then `.venv/bin/python -m unittest discover -s tests -v` and `.venv/bin/python -m unittest discover -s tests/integration -v`.** Require exact parity across the full suite. If genuine capture incompatibility or numerical mismatch blocks correctness, preserve the reproduction and stop this candidate; do not loosen comparisons or mark a skipped candidate as passing.
- [ ] **Step 7: Document the experimental flag, single-shape memory policy and capture cost, then commit with `feat: add exact synthesis graph execution control`.** This enables evaluation; it does not change the default or claim acceleration.

### Task 4: Measure the candidate against same-session controls

**Files:** Modify `hpcm_bench/native_evaluate.py`, `hpcm_bench/native_analysis.py`, their corresponding unit tests and `scripts/analyze_codec_repeats.py`.

**Interfaces:**
- Evaluator gains `--execution-control synthesis-graph`; omission retains the original three-case schema and six rounds.
- With the flag, ordered cases are `upstream`, `native-serial`, `native-overlap`, `native-overlap+synthesis-graph`. The fourth calls the public session with `backend='native-overlap', execution='synthesis-graph'`.
- Candidate metadata adds `cases`, `round_count=8`, `samples_per_round=5`, `execution_control`, per-image capture statistics and source identities. Eight cyclic rounds give 40 measurements per case, 160 exact timed reconstructions per photo and equal timing positions. All cases receive ten warm-ups.
- Analyzer's `validate_record(row, run, *, cases=None, round_count=6) -> None` defaults to the historical three cases. When metadata selects the candidate protocol, enforce the exact four-case/eight-round schema. `analyze` returns candidate-vs-eager-native-overlap ratios in addition to existing comparisons.
- Repeated-session analysis consumes this validated schema without combining it with three-case baseline sessions.

- [ ] **Step 1: Write protocol tests.** Using `rotating_orders` from `stage_study`, assert four cases occupy each position twice over eight rounds; assert `8 * 5 == 40` samples/case and `4 * 8 * 5 == 160` checked reconstructions/photo. Keep existing dataset-selection tests. Actual historical three-case rows must still pass existing validation; candidate metadata paired with a historical row must fail for missing controls.
- [ ] **Step 2: Run `.venv/bin/python -m unittest discover -s tests -p 'test_native_*.py' -v`.** Observe the new protocol/interface checks fail before implementation.
- [ ] **Step 3: Extend evaluator/analyzer with explicit case descriptors.** Retain actual source-image encoding, saved-file rereading, encoder-byte comparison, upstream/native exact audits, synchronized timing and exact checks after every timed decode. Keep all case dispatch inside the timer. For each image, measure first graph decode separately; warm-ups must populate the graph before timed rounds. Assert capture count does not change within timed rounds. Save early metadata, raw rounds and final provenance, including both packages, graph code, native artifacts, GPU identity, runtime versions and final source/checkpoint/manifest guards. Old JSON files remain unchanged.
- [ ] **Step 4: Commit the runnable development protocol before the pilot.** Add `--split development|all` (default `all`); metadata records the split and exact manifest membership. Development output must never pass full-set analysis. Run the focused protocol tests and commit the evaluator/analyzer changes with `feat: add balanced GPU feasibility protocol`; the evaluator must continue to reject uncommitted runtime sources.
- [ ] **Step 5: Run a development-only pilot before reporting.** Run six Kodak and two CLIC development images using `--split development --execution-control synthesis-graph`, with a new output directory per dataset. Require real audits and every timed reconstruction to match. Reject the candidate if either development dataset fails the proposed 2% threshold or any development image regresses more than 5%; record a negative result and proceed directly to Task 5 without reporting measurements.
- [ ] **Step 6: Add corruption guards using an actual completed pilot row.** Alter a copied row's capture counter during timing, remove one fourth-control sample, or change its source digest; assert validation raises. Store required actual measurement fixtures with a digest inventory and documented restoration, not fabricated success dictionaries. Run all unit and integration checks, then commit with `test: guard actual GPU candidate measurements`. If guards expose a runtime defect, fix it and repeat the development pilot on the committed fix before proceeding.
- [ ] **Step 7: Freeze source and configuration before reporting.** Run three fresh full-set processes per dataset in distinct new directories, each with the candidate flag and the same conditions as Task 1. Example: `env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --dataset kodak --execution-control synthesis-graph --output results/exact-gpu-candidate-kodak-s1`. Repeat sequentially for each dataset/suffix. Every session contains all four controls; do not splice baseline timings from Task 1 into candidate comparisons. Do not tune after inspecting reporting results.
- [ ] **Step 8: Analyze actual completed sessions with `analyze_codec_repeats.py`.** Require all three comparable sessions per dataset; report paired ratios, per-image regressions, peak allocation, capture/first-decode and warmed latency. Separately run a real mixed-shape file sequence and report inclusive wall-clock operation costs, with no generalization from a warm single-shape run to arbitrary file workloads.

### Task 5: Record the outcome and choose the next research question

**Files:** Update `docs/exact-gpu-evidence.md`, `docs/NEXT_INTEGRATION.md` and `docs/CODEC_USAGE.md`; create `docs/revisions/2026-11-06-exact-gpu.json` only when execution evidence exists (use execution date if later).

**Interfaces:** Evidence registry records actual source revisions, immutable report/trace/archive digests, exactness outcomes and one `decision`: `retain-experimental`, `reject`, or `blocked-prerequisite`. No invented timings or completed status for interrupted sessions.

- [ ] **Step 1: Evaluate the frozen promotion rules.** Require all real-file correctness checks, three complete comparable sessions per dataset, at least 2% reduction against native-overlap in every dataset/session, and no >5% per-image median regression. If any gate fails, report which one and retain the eager default. Passing permits retaining the opt-in control; changing the default is a separate deployment decision.
- [ ] **Step 2: Run an independent review of runtime lifetime, exactness, experiment selection and provenance.** Fix concrete defects with targeted real-data regressions. Any runtime/timing change after measurement invalidates its applicability to the new revision and requires fresh candidate measurements; documentation-only edits do not.
- [ ] **Step 3: Verify historical manifests/checkpoint again and archive new evidence with verified hashes.** Cite actual test commands/results. Commit only the evidence and documentation with `docs: record exact GPU feasibility decision` after validation.
- [ ] **Step 4: Write the next hypothesis from the measured outcome.** If launch overhead is material, keep graph replay as a generic control for future work. If computation dominates or the graph regresses, use the saved kernel evidence to scope one stage-3 prior or synthesis specialization. Before that implementation, refresh primary-source prior art, specify the exact avoided work and decoder-available inputs, and create a separate design/plan with the same gates. Generic graph capture alone is not a research contribution.

## What comes after this milestone

1. **HPCM-specific optimization:** one evidence-backed stage-3 prior or synthesis hypothesis; avoid assuming that tensor reuse is legal when stage inputs change.
2. **Generalization:** independent device/runtime checks and a predeclared new photograph set, reporting exactness and per-resolution results separately. The current reporting set has already been observed historically, so describe it as a fixed reporting split rather than an untouched blind test.
3. **Practical release:** only after a supported execution configuration is settled, address installation portability and deployment. A UI/service, training, a new entropy format and adaptive stream allocation remain outside this plan.

## Stop condition and handoff

This milestone is complete when it produces verified repeated controls, current shared-path profiles, and a documented positive or negative decision on the single graph candidate. A rejected candidate is a valid research outcome; it is not permission to keep expanding the optimization search.

Execution selected by the user: **parallel agents** for independent files, with serialized GPU checkpoints and measurements. Test cadence: one infrastructure checkpoint, one graph correctness checkpoint, then candidate evaluation and final validation as justified by changes. This supersedes the per-step test invocations above; meaningful tests still accompany each deliverable. Source remains fixed during baseline/candidate measurement series. Controller rulings and progress are recorded in `2026-11-06-exact-gpu-decoding-progress.md`.

Self-review: preservation and dataset requirements map to Tasks 1–5; real-file correctness and five Review Focus conditions map to Tasks 1–4; all new callable interfaces are declared above. Future algorithm development and release work are explicitly separate scopes. No implementation or benchmark was executed while preparing this plan.
