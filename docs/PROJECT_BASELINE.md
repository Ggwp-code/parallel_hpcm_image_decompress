# Project baseline: HPCM foundation, 2026-11-06

Baseline ID: `hpcm-foundation-2026-11-06`.

This baseline captures the existing decoder implementation, tests, experiment evidence and limitations before the next integration. No application, decoder or test code was changed during this preparation. The next implementation is described in [the integration contract](NEXT_INTEGRATION.md); it has not started.

## Review conclusion

The project contains working decoder revisions, but they have been organized as research experiments rather than a usable codec release. At review time the project root had an empty, read-only `.git` directory and no Git history. Experiment names such as `stage-study-v3` identify result iterations, not source commits. The initial source checkpoint must capture the current state honestly; historical commits must not be invented.

The tests execute actual neural encoding, saved-file decoding and native entropy coding. They are meaningful evidence, but several depend directly on ignored local experiment directories. A source checkout alone cannot run them. A benchmark runner is also the main way to select the optimized decoder: there is no ordinary encode/decode entry point for an arbitrary photograph.

## Implemented components

| Component | Implementation | Current integration |
| --- | --- | --- |
| Fixed model loading and reference decoder | `hpcm_bench/baseline.py`, pinned upstream | Actual HPCM checkpoint and original coder; immutable reference |
| Saved compressed file format | `hpcm_bench/bitstream.py` | `HPCMB001`, 112-byte header, geometry/checkpoint/integrity checks |
| Dependency-preserving fusion overlap | `hpcm_bench/variants.py` | Scoped wrapper around real model decoding; immutable working control |
| Exact optimized entropy decoder | `native/stage_ans.cpp` | Compiled native linear/binary/dense lookup and independent streams |
| Model/backend connection | `hpcm_bench/native_runtime.py` | Uses native decoding inside actual HPCM; scopes and restores module state |
| Full-model evaluation | `hpcm_bench/native_evaluate.py` | Encodes photographs, saves/reads files and compares actual decoder backends |
| Evidence checks and profiling | `native_analysis.py`, `stage_study.py`, `scripts/profile_native_blocks.py` | Measurement/provenance tooling; not the application interface |

The reference source and working overlap remain protected by `docs/baseline-reference.json` and `docs/overlap-reference.json`.

## Selected baseline configuration

- Upstream: `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36` from LIC-HPCM.
- Model: HPCM-Base, MSE lambda 0.0067, unchanged pretrained checkpoint.
- Checkpoint SHA256: `72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379`.
- Execution controls: original decoder; native serial with explicit `binary` lookup; native binary plus fusion overlap.
- Candidate for the next integrated default: native binary plus fusion overlap, subject to the release gates below. Original and native serial stay available as comparisons and rollback choices.
- Runtime evidence: Python 3.10.22, PyTorch 2.5.1 CUDA 12.4, RTX 3070 Laptop 8 GiB, batch size one. Prepared coding tables are reused.
- File compatibility: all three controls consume the same existing `.hpcm` format. No new entropy partitions, training or checkpoint changes are promoted.

`NativeRuntime` currently defaults to `lut`, and its dedicated model integration class uses `lut`. Binary is exercised by the real full-model benchmark and all-mode native corpus tests. The selected public configuration must become explicit in the next integration; the current defaults are not silently changed in this baseline.

## Evidence accepted for this checkpoint

| Evidence | Status | Supported conclusion |
| --- | --- | --- |
| Original and overlap reference manifests | Verified during baseline preparation | Historical source and results remain intact |
| `results/stage-study-v3/report.json` | Complete CPU study with reference/native provenance and balanced configuration order | Held-out main entropy speedup 3.9195×; not full decoder speedup |
| `results/native-clic-v1/report.json` | Complete, eight fixed native-resolution photographs | 720 exact timed reconstructions; 4.7175% lower held-out latency for native binary plus overlap |
| `results/native-full-v1` Kodak records | Recovered, provisional | 2,160 recorded exact outputs and approximately 4.92% held-out reduction; final experiment provenance guard did not execute |
| `results/native-blocks-analysis-v2.json` | Corrected development-only diagnostic | Large GPU regions are stage-3 priors and synthesis; not a clean timing comparison |
| Previous verification | 25 unit checks and 14 real-photograph integration groups passed | Recorded correctness of the current implementation; test count is not an integration or novelty claim |

The CLIC result is one session on one laptop, with six reporting images. Independent-session confirmation remains outstanding. Native measurements exclude file I/O, encoding and model/table preparation. Exactness means agreement with the original lossy decoder, not lossless recovery of the input photograph.

During this preparation, only read-only evidence audits were run: both protected manifests, checkpoint, upstream pin, corpus/source-file hashes, 32 selected photograph hashes, CLIC metadata/source snapshots/files/raw measurements, and current CPU-study source identity. Tests and GPU benchmarks were not rerun.

## Gaps to resolve before promoting a usable revision

1. **Revision tracking:** create one real current-state source checkpoint. Record future changes as focused commits with their code change and evidence; do not manufacture historical experiment commits.
2. **Application boundary:** provide one file-to-file codec path that uses the same runtime as evaluation. An ordinary decode must not need Kodak/CLIC data, benchmark output or a prior encode in that process.
3. **Artifact restoration:** tests currently require local historical artifacts. The baseline evidence bundle preserves those exact bytes. A later fixture/bootstrap contract must make these dependencies explicit and verifiable.
4. **Selected backend coverage:** make binary lookup explicit and exercise the selected backend through the public path, including fresh-process decode and exception recovery.
5. **Lifecycle:** the current backend wrapper changes a module-level decoder factory and forbids nested contexts. The first integration must serialize use and own setup/restoration; concurrent service use is not supported by this baseline.
6. **Evidence maturity:** repeat complete Kodak and CLIC comparisons with the integrated path before a stable performance claim. Historical results retain their original source and selection identities.

## Local checkpoint artifacts

The machine-readable inventory is `docs/baselines/2026-11-06-foundation.json`. Its hashes identify:

- the complete source/documentation snapshot, excluding the inventory itself;
- exact historical experiment artifacts, the 24 Kodak and eight selected CLIC photographs, the real stage corpus, and compatible native binaries/build metadata;
- external prerequisites that are not bundled: checkpoint, pinned upstream checkout, Python environment and CUDA driver/runtime.

Local archives are stored under `artifacts/baselines/hpcm-foundation-2026-11-06/`. Keep them outside Git; track their inventory and digests. They are a local recovery checkpoint, not a public dataset/model redistribution or a self-contained environment image. No remote publication is requested.

Restore archives only into an empty destination or after verifying existing files; do not overwrite a newer working tree. Recreate the documented environment, obtain the fixed upstream revision and checkpoint, verify their hashes, and restore the evidence paths. Native binaries require the recorded compatible ABI/toolchain environment. Historical reports retain their original paths; moving to another environment requires recording fresh provenance for new experiments.

## Revision acceptance rule

A future revision must name the behavior it changes, its source commit, checkpoint/configuration, real files exercised, exactness result, and any performance evidence. Tests accompany that code revision. They do not constitute a revision on their own. Diagnostic results remain linked evidence rather than a growing set of application entry points.
