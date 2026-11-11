# Dependency-Aware Parallel Decoding for Hierarchical Learned Image Compression

Build on HPCM-Base to investigate CPU/GPU execution while preserving its trained dependencies and original real-bitstream baseline. Three validated sessions show median reporting latency reductions of 5.01% on Kodak and 4.58% on the fixed eight-image CLIC selection versus upstream; the incremental gains over native serial are 0.80% and 1.01%. This is a limited engineering result on one checkpoint and laptop GPU; see [the repeated evidence](docs/exact-gpu-evidence.md). The next development experiment tests [selective exactness](docs/selective-exactness-protocol.md): preserve entropy decoding while measuring the latency and quality effects of reduced-precision terminal synthesis.

The [development-only FP16 synthesis probe](docs/selective-exactness-evidence.md) passes its 15% gate: three fresh processes on the six Kodak development images show 33.97% median lower total decode latency versus native overlap, with a worst source-image PSNR loss of 0.000287 dB. Entropy symbols, table indices and latents remain exact; reconstructed pixels differ. This is one checkpoint and GPU, with no full-dataset performance, BD-rate, cross-device or generic-optimizer superiority claim. The public codec remains unchanged.

- [Project design](docs/superpowers/specs/2026-11-06-neural-compression-design.md)
- [First implementation plan](docs/superpowers/plans/2026-11-06-hpcm-baseline.md)
- [Progress and decisions](docs/superpowers/plans/2026-11-06-hpcm-baseline-progress.md)

## Current project checkpoint

Start with [the reviewed baseline](docs/PROJECT_BASELINE.md) and [the next integration contract](docs/NEXT_INTEGRATION.md). The shared file-to-file codec is implemented in hpcm_codec; the evaluation adapter uses its runtime. The baseline snapshot remains preserved, and implementation/evidence revisions are tracked separately.

## Ordinary file codec

The shared codec integration is available through `hpcm-codec` after an editable install. Its implementation revisions, complete real-photo sessions, actual CLI example and timing limits are recorded in [shared codec evidence](docs/shared-codec-evidence.md). See [codec usage](docs/CODEC_USAGE.md) for file-to-file commands, explicit backends and timing semantics. It reuses the existing fixed-model codec; it does not introduce a new compression method.

## Setup

Run commands from this project directory on Linux with a working NVIDIA driver and a C++ compiler. The baseline uses Python 3.10 and PyTorch 2.5.1 CUDA 12.4. This modern runtime differs from the paper's original environment; exact codec checks are required before comparisons.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. In this workspace a verified uv binary is retained at `.runtime/tools/uv`; substitute that path for `uv` below when it is not on PATH.

```bash
UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python" uv venv --python 3.10 --managed-python .venv
UV_CACHE_DIR="$PWD/.cache/uv" uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
UV_CACHE_DIR="$PWD/.cache/uv" uv pip install --python .venv/bin/python -r requirements-hpcm.txt
git clone https://github.com/lyq133/LIC-HPCM.git third_party/lic-hpcm
git -C third_party/lic-hpcm checkout d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36
env -u DEBUG_BUILD .venv/bin/python third_party/lic-hpcm/src/entropy_models/entropy_coders/unbounded_rans/setup.py build_ext --build-lib "$PWD/.runtime/hpcm-native" --build-temp "$PWD/.runtime/hpcm-build"
```

The native extensions build outside the reference checkout. The benchmark refuses a changed upstream revision or dirty source. This revision predates the author's January 2026 ParameterList change and strictly loads the released checkpoint without inventing missing parameters. HPCM and its arithmetic coder retain their upstream licenses in `third_party/lic-hpcm/`; this project does not claim authorship of them.

Reports identify both loaded native binaries by path and SHA256. If `.runtime/hpcm-native/build.json` exists, its compiler/build notes are included and its recorded binary hashes must match. Remove or regenerate that local metadata after rebuilding different binaries. Without it, build details are explicitly null, while actual loaded binary hashes remain recorded.

Download the HPCM-Base MSE lambda 0.0067 weights using the link in the [author's README](https://github.com/lyq133/LIC-HPCM#pretrained-model), and one public Kodak image:

```bash
mkdir -p checkpoints data/kodak
.venv/bin/gdown 1HIzsEqAPztaMh0Frqec4TtRwoc7uxO97 -O checkpoints/hpcm-base-mse-0.0067.pth.tar
curl --fail --location https://r0k.us/graphics/kodak/kodak/kodim01.png --output data/kodak/kodim01.png
```

The author-linked weights must be the plain state dictionary. Loading is strict and uses `weights_only=True`. Do not replace it with unrestricted pickle loading if another checkpoint format is encountered.

## Run the baseline

Short setup/correctness check:

```bash
.venv/bin/python -m hpcm_bench.baseline --image data/kodak/kodim01.png --checkpoint checkpoints/hpcm-base-mse-0.0067.pth.tar --output results/smoke --warmup 2 --repeats 5
```

Development baseline: 10 warm-ups, 30 measured decodes, then one separate profiler pass:

```bash
.venv/bin/python -m hpcm_bench.baseline --image data/kodak/kodim01.png --checkpoint checkpoints/hpcm-base-mse-0.0067.pth.tar --output results/baseline-reproduction --profile
```

Outputs:

- `report.json`: raw full-decoder samples, median/p95, package and artifact provenance, actual payload sizes, and exact correctness results.
- `trace.json`: CPU/CUDA Chrome trace for investigating context prediction, fusion, indices, entropy decode, and synthesis.
- `profile.txt`: diagnostic profiler summary. These instrumented measurements are separate from reported clean latency samples.

The audit checks all 12 entropy calls (hyperprior plus 11 main-latent steps), including their residual symbols and table indices. It also checks main latents and clamped reconstructions against the evaluation forward path. Auditing is removed before timing. Inputs use RGB conversion and symmetric zero padding to multiples of 256, followed by cropping to original dimensions.

Latency includes the in-memory real decoder and final crop, with CUDA synchronization at boundaries. Loading, image I/O, encoding, auditing, and profiling are excluded. `payload_bpp` counts the two original entropy payloads per original image pixel. It **does not include a container header**; `container_bpp` is null until a format is introduced and counted. `psnr_float_db` uses unrounded RGB tensors and is not the paper's rounded 8-bit PSNR convention.

Use a separate output directory for each run. A single Kodak development image establishes feasibility, not a general speedup or final evaluation. Keep laptop power mode and competing load consistent for later comparisons. GPU commands may need to run outside the Codex filesystem sandbox even when `nvidia-smi` works in a normal terminal.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s tests/integration -v
```

The first command runs focused unit guards. The second runs required CUDA integration on all 24 real Kodak photographs, saved compressed files, a fresh decoder that has never encoded the image, odd-size real-photo crops, corrupted files, changed checkpoints, and interruptions during decoding. Missing data or CUDA is an error in that explicit integration command, never a skipped success. The former random-image integration test has been replaced; no model or decoder output is mocked. Unit tests alone do not establish codec correctness or acceleration.

Acquire the complete photograph suite before integration:

```bash
.venv/bin/python scripts/download_kodak.py
```

The downloader records sources, dimensions and hashes in `docs/kodak-manifest.json`. IDs 01–06 are fixed development images, and 07–24 are fixed reporting images. Tests and benchmarks require the preserved original baseline artifacts locally so they can verify their hashes; a fresh checkout must also restore those archived artifacts, not regenerate different historical timings under the same identity.

## Real-photo scheduling comparison

```bash
.venv/bin/python -m hpcm_bench.evaluate --output results/overlap-kodak-repeat --profile
```

The evaluator compares unchanged `upstream`, matched `deferred-serial` control and `fusion-overlap`. It encodes each real image, saves and reads a checksummed `.hpcm` file, and verifies all 12 symbol/index vectors, main latents and reconstructed tensors. Every measured reconstruction is also checked outside its timer. The research format includes dimensions, checkpoint identity and a header/payload integrity digest; complete-file bitrate includes all 112 header bytes.

Each image/variant receives 10 warm-ups and six rotated rounds of five measured decodes: **30 samples per image/variant, 2160 measured decodes across all 24 photographs**. The runner refuses smoke-sized repeat counts and existing output directories. It saves compressed files, decoded PNGs, per-image JSON, raw round samples, paired control ratios, CSV comparison and a separate CPU/CUDA trace. Development and reporting summaries remain separate. No positive speedup is assumed.

Use `python3 scripts/restore_baseline.py --verify-only` to check the declared local evidence prerequisites; see [fixture restoration](docs/CODEC_USAGE.md#restore-research-fixtures-explicitly).

Original baseline source and measurement artifacts are protected by `docs/baseline-reference.json`; new evaluation never writes to `results/baseline/`. The checkpoint must match the original baseline's recorded hash. Do not run the original baseline command with the historical output path if you intend to preserve those results.

The completed first comparison is documented in [real-photo overlap evidence](docs/overlap-evidence.md). Across the 18-image reporting set, the observed geometric mean speedup was **1.02013×** over unchanged HPCM (**1.973% lower latency**) and **1.02772×** over the matched serial control. All 2160 timed reconstructions were exact. Final verification passed **12 focused unit tests and 7 real-data integration scenario groups**, including all 24 photographs and a fresh decoder. These are one-session results on this laptop, with no claim of generalization to higher resolutions or other devices.

## Strong serial controls and research gate

The [research design](docs/superpowers/specs/2026-11-06-stage-budget-research-design.md) asks whether critical-path-aware stage allocation can improve complete decoding under a complete-file byte budget. Generic independent streams or CPU/GPU overlap are not novelty claims.

The [full-model evidence](docs/native-full-evidence.md) distinguishes recovered provisional Kodak measurements from the separate native-resolution run.

A separate bounds-checked native coder supports linear, binary and dense lookup, plus independent OpenMP streams. It leaves the upstream coder and working overlap implementation untouched. The [real-stage evidence](docs/native-stage-evidence.md) records the corrected balanced CPU measurements and their limits.

```bash
.venv/bin/python -m hpcm_bench.stage_corpus
.venv/bin/python scripts/build_stage_ans.py
env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.stage_study --output results/stage-study-repeat
```

The corpus command requires the preserved overlap-v1 saved photograph files. Capture and benchmark output directories must be new. Prepared CPU tables are measured separately and reused during decoding. CPU results do not imply full-model speedup.

Native integration additionally requires the verified CLIC professional archive and native-resolution image manifest. Prepare them with `scripts/prepare_clic.py` after acquiring the archive specified there. The fixed selection contains six reporting and two development photographs, without resizing.

```bash
env OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --study results/stage-study-v3/report.json --output results/native-full-repeat
```

Use `--dataset clic` or `--dataset kodak` for a separate full fixed-set session. Metadata is written before timing so interruption preserves setup identity.

This compares original HPCM, the development-selected native serial control, and native serial plus preserved fusion overlap. All 24 Kodak and eight fixed native-resolution CLIC photographs receive 30 synchronized full decodes per variant, with exact checks after every timer. Each photograph is encoded, saved and read before evaluation. Table preparation, peak GPU allocation, raw round samples, implementation hashes and separate profiles are recorded. Single-session evidence still requires independent repetition before general claims.

## First measured result

The initial baseline ran on the RTX 3070 Laptop GPU and passed its original 11-test suite. On development image `kodim01.png` (512 × 768), 10 warm-ups and 30 measured decodes produced median **173.18 ms**, p95 **174.03 ms**, and **0.46167 payload bits/pixel**. All residual symbols, table indices, main latents, and clamped reconstructions matched exactly. These historical one-image results remain preserved; the real-photo suite above supersedes the earlier limited integration coverage.

See [baseline evidence and interpretation](docs/baseline-evidence.md) for metadata, raw artifact links, and the next experiment.
