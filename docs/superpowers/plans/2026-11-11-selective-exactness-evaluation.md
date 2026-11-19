# Selective Exactness Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for the main implementation. Independent asset and environment preparation is delegated under superpowers:dispatching-parallel-agents. GPU jobs remain serialized.

**Goal:** Evaluate exact-entropy decoding with freely optimized terminal synthesis across released rates, real datasets, another model family, and valid generic runtime baselines. Reframed 2026-11-11 after the tuned FP32 control: TF32 and FP16 synthesis are the variants (the control first labelled channels-last was TF32; layout alone gives nothing), and FP16 is also reported as its increment over TF32 (see `docs/selective-exactness-protocol.md`).

**Architecture:** Add an experimental `hpcm_research` package; keep the pinned upstream, fixed public codec, original checkpoint and historical results unchanged. Reuse actual native entropy decoding, saved containers and evidence hooks. Each checkpoint has a registry digest, each dataset has a full manifest, and each run has immutable output, raw samples and separate development/reporting summaries.

**Tech Stack:** Existing Python 3.10 / PyTorch 2.5.1 CUDA 12.4; separate environment overlay for compatible TensorRT, Torch-TensorRT, CompressAI and plotting/metrics.

**Spec:** `docs/selective-exactness-protocol.md`; user authorized the wider evaluation, downloads/installations and continued execution on 2026-11-11. Git push remains prohibited; no second GPU is available.

## Global Constraints

- Preserve all baseline identities and historical artifacts; the public `CodecSession` checkpoint guard stays fixed.
- Verify every checkpoint against its frozen registry digest before comparison; compare each rate against its own unmodified model.
- Real photographs, real encoding, saved-file rereading and native symbol/index/latent audits are mandatory.
- Full manifests are required for dataset claims. Development probes remain explicitly labeled.
- No acceleration claim for an invalid entropy path or an unsupported runtime fallback disguised as full conversion.
- Record all measured raw samples, rotating order, same-session exact/native controls, quality changes and failures.
- No pooling samples across processes as independent sessions. Report actual bitrate and common-quality-interval BD-rate.
- GPU operations run one at a time. Leave the unavailable second-device result explicitly pending.

## Review Focus

- A manifest entry with a missing/wrong checkpoint must fail before model loading or timing.
- A generic optimizer may change table indices even when image differences look small; audit before timing and use the bounded native coder.
- A partially supported compiler must disclose graph breaks/fallbacks and setup cost.
- Nonmonotone or disjoint RD curves must not silently extrapolate a BD-rate.
- Large native images may exceed device memory; retain failure records without resizing or reporting a partial set as full.

### Task 1: Acquire and freeze the evaluation inputs

**Files:** `scripts/prepare_research_assets.py`, `docs/research-assets.json`, `docs/research-assets-status.md`, new checkpoint/data directories; separate research environment and pinned requirements.

- [ ] Inventory official HPCM core rates and ancillary releases; download available checkpoints, verify the preserved checkpoint, and record local SHA-256/source provenance.
- [ ] Acquire and validate complete Tecnick RGB photographs; reuse full Kodak and full 41-photo CLIC manifests.
- [ ] Install the second family and generic runtime dependencies in an isolated overlay without modifying `.venv`.
- [ ] Validate manifests and environment; record unavailable assets honestly.

### Task 2: Add experimental multi-checkpoint HPCM sessions

**Files:** `hpcm_research/session.py`, `tests/integration/test_research_session.py`.

**Interface:** `ResearchHpcmSession(entry)` preserves the existing `encode_file` / `decode` behavior and evidence shape while accepting only the given digest-verified registry entry; no modification to `hpcm_codec/session.py`.

- [ ] Write and run a real-Kodak failing integration test for the new session against the fixed public codec.
- [ ] Implement model loading and native-table preparation using pinned Base/Large source; keep other release architectures separate until compatible code is pinned.
- [ ] Prove exact saved-container, symbol/index/latent/reconstruction parity against the original fixed session over all Kodak images.
- [ ] Run at least one additional acquired rate through the same real-file path; do not infer compatibility from state-dict loading alone.

### Task 3: Add the second model family and runtime candidates

**Files:** `hpcm_research/compressai_codec.py`, `hpcm_research/variants.py`, focused integration coverage.

- [ ] Use a released CompressAI scale-hyperprior family, with actual native ANS encoding/decoding and exact symbol/index/latent evidence.
- [ ] Preserve immutable saved streams and report payload/container rates separately.
- [ ] Add terminal TF32 and terminal FP16 synthesis, whole-decoder channels-last and whole-decoder TF32 (audit entropy first; expected to break exactness), whole-entrypoint `torch.compile`, and supported TensorRT neural partitions.
- [ ] Record exact conversion coverage and failures; preserve a strongest working generic baseline instead of only failed naive cases.
- [ ] Verify every valid candidate against encoder and exact decoder evidence before timing; record reconstruction distortion explicitly.

### Task 4: Evaluate, summarize and plot

**Files:** `scripts/evaluate_selective_exactness.py`, `hpcm_research/analysis.py`, meaningful numerical/manifest tests, new result directories and evidence docs.

- [ ] Start with full Kodak across the released MSE rate series to establish actual RD curves, then expand the frozen matrix to the remaining metrics/models/full CLIC/Tecnick.
- [ ] Record actual rates and source-image PSNR/MS-SSIM; run same-session rotating eager/native/selective/generic controls with raw latency samples.
- [ ] Repeat completed performance series in independent processes; report per-process paired estimates and ranges.
- [ ] Compute BD-rate only on common monotone quality intervals, with numerical boundary tests; create standalone RD/latency figures.
- [ ] Run explicit integration tests, verify baseline integrity, review evidence and commit locally.
- [ ] Mark second-device evaluation pending until a host/device is supplied; no generalization or CPU-stream-headroom claim meanwhile.
