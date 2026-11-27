# HPCM baseline evidence — 2026-11-06

The first implementation milestone runs the actual pretrained HPCM-Base entropy coder on the user's laptop GPU. No decoder optimization has been applied.

| Measurement | Result |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3070 Laptop GPU, 8192 MiB |
| Driver queried during setup | 615.78.08 |
| Source | `d37e2b3dc06f0400f5b0b0527578ef4d78bf5b36`, clean |
| Checkpoint | HPCM-Base, MSE lambda 0.0067 |
| Runtime | Python 3.10.22, Torch 2.5.1+cu124 |
| Development image | Kodak `kodim01.png`, 512 × 768 |
| Padding | None needed for this image; multiples of 256 |
| Thread settings | 1 intra-op, 1 inter-op |
| Warm-ups / measured repeats | 10 / 30 |
| Median decoder latency | 173.176468 ms |
| p95 decoder latency | 174.0270417 ms, linear interpolation |
| Entropy payload | 22692 bytes, 0.461669921875 bits/original pixel |
| Peak allocated GPU memory during clean measurement | 551784960 bytes, includes resident model/input allocations |
| Reconstruction PSNR | 29.7864 dB, unrounded RGB tensor convention |

The two entropy payload lengths exclude container metadata, matching the upstream reporting convention. Complete-container bitrate is not reported. The PSNR convention differs from upstream test.py's rounded 8-bit comparison. The newer runtime and laptop hardware also differ from the paper; these measurements do not claim to reproduce its timing or aggregate Kodak results.

## Correctness and verification

- All 12 entropy calls (hyperprior plus 11 main-latent steps) recover exactly the encoded integer residuals with identical probability-table indices.
- Main decoder latents and clamped reconstructed tensors exactly match the evaluation forward path on the fixed execution configuration.
- The same audit passes on a seeded random 256 × 256 image in the CUDA integration test.
- Full suite: `HPCM_RUN_GPU_TESTS=1 .venv/bin/python -m unittest discover -s tests -v` → **11 passed**, no skips. Non-GPU tests cover odd-dimension padding/cropping, mismatches, timing summaries, clean-source checks, and native artifact identity.
- A fresh read-only review found missing native coder provenance. The added regression test failed before the fix and passes afterward. Reports now hash the actual loaded extensions and check optional build metadata against those hashes.

## Local artifacts

- [Raw samples and report](../results/baseline/report.json)
- [CPU/CUDA trace](../results/baseline/trace.json)
- [Diagnostic profiler table](../results/baseline/profile.txt)
- [Checkpoint/input hashes and download sources](artifact-manifest.json)
- [Installed package versions](baseline-environment.txt)
- [Native build snapshot](baseline-native-build.json)

Large runtime, checkpoint, data, and result files are ignored by Git. The trace and report links refer to artifacts in this workspace; reproduce them with the commands in the root README when using a fresh checkout.

## Interpretation for the next experiment

The separate instrumented decode took approximately 185.5 ms on the CPU timeline; clean latency measurements above exclude this profiler pass. Its GPU annotation spans identify image synthesis at approximately 72.3 ms, fine-scale context prediction across six calls at 56.2 ms, and progressive context-fusion work across scales at approximately 9.5 ms. These are diagnostic annotations, not additive independent CPU costs or a substitute for clean component benchmarks.

Synthesis and context prediction are substantial fixed costs. Context fusion is a smaller branch, so overlapping it with CPU entropy work has bounded headroom on this workload. The next experiment should separate host index transfer, native rANS decoding, and output transfer before selecting an overlap schedule. Preserve all exact audit checks; measure a straightforward implementation cleanup separately from scheduling. Avoid inferring CPU entropy time directly from a scope that includes transfers and synchronization.

## Compatibility decision

The current upstream HEAD failed strict checkpoint loading because a January 2026 change converted unregistered scaling tensors into a ParameterList. The official released checkpoint lacks those ten new state keys. Pinning the earlier September 2025 release revision restores strict compatibility and preserves the original identity scaling tensors. No missing weights were synthesized and strict loading was not relaxed. Native coder sources are identical between the initially fetched HEAD and this compatible pin.
