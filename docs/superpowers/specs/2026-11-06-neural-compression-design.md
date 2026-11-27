# Dependency-Aware Parallel Decoding for Hierarchical Learned Image Compression

Status: project direction approved on 2026-11-06. This replaces the earlier channel-grouping proposal. Implementation begins with a reproducible HPCM baseline; optimization claims remain hypotheses.

Current stage: the preserved baseline and first fusion-overlap experiment are complete. See [the real-photo validation design](2026-11-06-hpcm-overlap-design.md) and [measured overlap evidence](../../overlap-evidence.md). The user requires substantive real-data integration and unchanged historical baselines; these rules are also recorded in root `AGENTS.md`.

## Purpose and constraints

Investigate whether exploiting computational independence inside HPCM reduces complete decoding latency while preserving the trained model, probability-table indices, decoded residual symbols, and reconstruction. The user selected execution optimization rather than changing context dependencies.

The user has a few weeks alongside other projects and an RTX 3070 Mobile. Three weeks at approximately 6–8 active hours per week remains a scheduling assumption. The GPU query outside the sandbox confirms an RTX 3070 Laptop GPU with 8192 MiB VRAM. CUDA programs in this session may require execution outside the sandbox. No paid services or training from scratch are required.

## Approaches

- **Selected:** preserve HPCM's trained dependencies; profile a task graph, overlap independent CPU/GPU work, and investigate independent entropy streams only when measurements justify them.
- **Deferred:** alter context dependencies or merge coding steps. This requires separate training and rate–distortion experiments; changing predicted means can change reconstructed latents even with frozen transforms.
- **Earlier fallback:** build a simpler scale-hyperprior codec. HPCM now supplies the actual foundation and comparison baseline.

## Hypothesis grounded in the implementation

HPCM-Base has 11 coding steps across three latent scales (2 + 3 + 6). After a step predicts entropy parameters, its progressive context-fusion update consumes those parameters and the prior context state, while entropy decoding consumes table indices and the compressed stream. The fusion update does not consume that step's newly decoded residual symbols.

Candidate overlap: perform probability/index preparation and necessary host transfer, then overlap GPU context fusion with CPU rANS decoding before both paths join for the next step. Preserve the actual symbol dependencies and the 11-step schedule. A profiler must establish useful overlap; the existence of a branch does not guarantee a speedup.

Use an explicit task graph: prediction → index construction/host transfer → entropy decode → latent assembly, with prediction/prior state → context fusion as an independent branch. The next prediction requires assembled latents and updated context. Treat hyperprior processing, cross-scale transitions, synthesis, and synchronization as measured parts of the complete decoder.

## Scope and milestones

1. **Baseline and dependency profile:** pin the official source and one HPCM-Base MSE checkpoint; build the real entropy coder; prove residual-symbol, table-index, latent, and reconstruction agreement; save repeated decoder measurements and an annotated CPU/CUDA trace.
2. **Execution optimization:** compare unmodified HPCM, ordinary implementation improvements, and dependency-aware overlap separately. Keep weights, coding tables, inputs, device settings, and probability predictions fixed.
3. **Evaluation:** repeat across a small reporting set and resolutions; report raw samples, median/p95 latency, memory, coded bytes, and limitations. Add native independent-stream decoding only if entropy decoding remains an important bottleneck.

Stop after the first milestone in the initial implementation session. It supplies the evidence needed to select the actual optimization; do not implement scheduling based solely on the paper diagram.

## First milestone design

- Pin official source `lyq133/LIC-HPCM` at commit `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36` in ignored `third_party/lic-hpcm/`. Do not edit the reference checkout.
- Use HPCM-Base, MSE lambda 0.0067, from the checkpoint link in the author's README. Record SHA256 of downloaded weights and input images. Load the tensor state dictionary strictly and with `weights_only=True`.
- Start with one public Kodak image as development evidence. Do not label a smoke run as final dataset evaluation. Keep final reporting images separate from optimization selection.
- Create a project-local Python 3.10 environment. Trial PyTorch 2.5.1 CUDA 12.4 with a small pinned inference dependency set rather than installing the author's unrelated full environment export. This is a compatibility port of the runtime, not a claim to reproduce the paper's original software configuration. Record every version actually used.
- Build upstream `_CXX` and `unbounded_ans` from source for the selected Python. Preserve upstream licenses. Use CPU CDF generation as in the original test path before moving the model to CUDA.
- Keep scale-table bounds 0.12 to 64 and 60 entries, matching upstream defaults. Use batch size one and symmetric zero padding to multiples of 256, matching upstream test.py. Crop reconstructed output back to original dimensions.
- Provide a local CLI taking an image, checkpoint, upstream directory, output directory, warm-up count, and repeat count. Default to 10 warm-ups and 30 measured runs; permit a shorter explicitly recorded smoke run.
- Audit correctness outside the timed path. Capture the exact encoded and decoded integer residuals and table indices for the hyperprior and each main-latent step. Also compare decoder latents with the evaluation forward path and compare clamped, cropped reconstructions exactly. Fail the run on a mismatch; do not silently apply a numerical tolerance.
- Warm up, then time the unchanged real decoder with CUDA synchronization at timer boundaries. Exclude loading, image I/O, compression, correctness instrumentation, and profiling from those latency samples. Include hyperprior decode, probability/index construction, transfers, rANS, assembly, synthesis, and final cropping.
- Save raw samples and JSON metadata, including source commit/dirty status, checkpoint and image hashes, GPU, Python/PyTorch/CUDA versions, thread settings, image/padded dimensions, scale-table settings, and peak allocated GPU memory. Report payload bytes and `payload_bpp` as the original implementation does; no complete-container bitrate claim until a real container is specified and counted.
- A separate profiled decode records context prediction, context fusion, index construction, rANS calls, hyper-synthesis, and image synthesis using CPU/CUDA events in a Chrome trace. Profiler timings are diagnostic and are not substituted for clean latency measurements.

## Acceptance and non-goals

The first milestone is complete only when the real pretrained codec round trip runs on the laptop GPU, exact correctness checks pass, reproducible commands exist, and actual samples/profile artifacts are saved. Unit tests alone do not establish codec correctness or speedup. If a checkpoint, compiler, CUDA access, or dependency prevents this, leave a precise blocker and finish all independent setup and tests.

Subsequent optimization success requires lower full-decoder latency beyond measurement variation while preserving correctness. Stream sharding can change file size and requires its own format/overhead accounting. Do not claim unchanged bitrate solely from unchanged neural weights.

No new neural architecture, end-to-end training, dependency pruning, per-image learned routing, GUI, multiple codec families, HPCM-1B, cross-device bitstream guarantees, or claimed speedup target belongs to this scope. No publication novelty is assumed.

## Research and reproducibility notes

- [HPCM paper](https://arxiv.org/html/2507.19125v1): hierarchy, progressive context fusion, training and coding protocol.
- [Official implementation](https://github.com/lyq133/LIC-HPCM): source, checkpoint links, custom arithmetic coder.
- [Wavefront parallelization](https://arxiv.org/abs/2607.19082): relevant scheduling prior art. The proposed HPCM overlap must demonstrate a specific contribution beyond routine implementation changes.
- Record laptop power configuration and competing load before final comparisons. Repeat measurements at the same resolutions and thread counts. Use median and p95 as descriptive summaries, with raw samples retained.

## Builder decisions

Module layout, test runner, result file names, and exact profiler annotations are implementation choices. No Git worktree can be created from the workspace's empty .git directory; work in the authorized project directory and do not overwrite that metadata. Any integration or publishing operation is a separate action.
