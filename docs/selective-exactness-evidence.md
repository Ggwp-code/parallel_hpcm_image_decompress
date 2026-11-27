# Selective exactness: synthesis FP16 development evidence

Status: the six-image latency gate passed in three fresh processes. This is development evidence for one fixed checkpoint on one GPU, not a new research claim or a reporting-set performance result.

## Decision

The median paired total decode latency reduction versus native overlap is **33.9683%**, with an observed process range of **33.9186–33.9687%**. All three processes exceed the prespecified 15% gate. This is measured complete decoding, not extrapolation from an isolated synthesis timer.

The mean source-image RGB PSNR change is **+0.00003211 dB**; the worst image changes by **-0.00028683 dB**. These six deltas reproduce across the three processes. Pixel tensors are not bit-exact to FP32 synthesis. This reports float-image PSNR only; it does not establish perceptual equivalence, PNG parity or zero BD-rate.

## Per-image results

Times below are medians across the three process-specific medians. PSNR is measured against the source image in [0,1] after clamping and cropping, before PNG quantization. Positive PSNR delta is an improvement. Overall gate statistics use paired ratios, rather than a ratio of these displayed summary times.

| Kodak dev image | FP32 synthesis ms | FP16 synthesis ms | Native-overlap total ms | Selective-FP16 total ms | FP32 PSNR dB | FP16 − FP32 PSNR dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kodim01 | 70.183 | 12.867 | 167.308 | 109.856 | 29.786437 | +0.000228 |
| kodim02 | 70.937 | 13.043 | 168.144 | 110.532 | 32.476505 | -0.000287 |
| kodim03 | 71.353 | 13.094 | 168.093 | 110.417 | 35.337391 | +0.000077 |
| kodim04 | 64.292 | 13.117 | 158.457 | 106.877 | 32.939833 | -0.000098 |
| kodim05 | 71.475 | 13.199 | 169.216 | 111.448 | 30.793536 | -0.000050 |
| kodim06 | 71.672 | 13.158 | 168.952 | 111.156 | 31.373279 | +0.000322 |

## Protocol and controls

The unchanged HPCM-Base MSE 0.0067 checkpoint is verified against the preserved baseline SHA-256 before comparison. Only a deep copy of terminal `g_s` is cast to FP16. The hyperprior, conditional priors, progressive fusion, native entropy coder, CDF/index construction and latent reconstruction remain unchanged. The FP32 latent-to-FP16 input cast and FP16-to-FP32 output cast are included in both isolated and complete timers. Both exact and half synthesis modules are resident during every control measurement.

Each process uses all six fixed Kodak development photographs at native resolution. Each photograph is loaded, encoded and audited against encoder symbols/indices/latents/reconstruction, saved to a new compressed file and reread. Upstream, native serial and native overlap are compared exactly. Selective FP16 is compared for exact residual symbols, table indices and synthesis-input latents, while reconstruction differences are measured explicitly. Raw half-synthesis output must be finite before clamping.

Isolated synthesis has 10 warmups and 20 timed calls per precision in four alternating rounds. Complete decode has 10 warmups and 40 timed calls per variant in eight rotating rounds. Every timed output is checked against that variant's audited output after the timer. Across three processes, this gives 2,880 timed complete decodes and 720 isolated synthesis calls. Upstream and native serial controls are retained in every process and in the raw reports.

Timings use synchronized wall-clock measurements without profiling. CUDA work was serialized. Runtime versions, GPU identity, numerical flags, OpenMP settings, checkpoint, manifest, implementation/native hashes and source snapshots are retained. Source/native/checkpoint/environment guards pass at each process end. Small CPU-only orchestration and documentation work occurred during GPU runs; no other GPU workload was launched by this session.

The repeat analysis checks actual saved-file hashes, source image hashes, the fixed six-image development split, encoder audit flags, all round orders and sample counts, medians reconstructed from raw samples, report identities and summary arithmetic. Per-image paired ratios are geometrically averaged within each process; the median and range across processes describe the result. Inner samples are not treated as independent sessions, and no confidence interval is inferred.

## Boundary verification

`tests/integration/test_selective_exactness.py` exercises all 24 original Kodak photographs through actual encoding, persisted-file rereading and native decoding. It compares exact upstream/native-serial/native-overlap controls, adds 0.01 to actual FP32 synthesis output, checks that reconstructed pixels change while every residual, index and latent remains identical, checks the copied FP16 synthesis, and restores exact decoding afterward. No fake entropy decoder output is substituted.

The explicit required integration suite passed **23 tests in 318.409 seconds**, with no skips, including this all-24-Kodak boundary test. Log: `results/selective-exactness-integration-20261111.log`. The six-photo performance data must not be presented as full-Kodak performance data.

## Reproduce and inspect

Experiment: `scripts/probe_synthesis_fp16.py` (development-only, not a supported codec backend). Run each process with a new output path:

```bash
OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python scripts/probe_synthesis_fp16.py --output results/selective-synthesis-kodak-dev-20261111-s1
.venv/bin/python -m unittest discover -s tests/integration -v
```

The three raw directories are `results/selective-synthesis-kodak-dev-20261111-s1`, `-s2` and `-s3`. Aggregate: `results/selective-synthesis-kodak-dev-repeats-20261111.json`. The one-off validation/analysis source is preserved at `results/analyze-selective-synthesis-repeats-20261111.py`. Output paths are exclusive; choose new names for future runs.

| Process | Report SHA-256 | Total reduction |
| --- | --- | ---: |
| `selective-synthesis-kodak-dev-20261111-s1` | `4a25225e4b0f3297079f259c4dc0cf840256c4b1c6df108c436cc0f1427dfd31` | 33.9186% |
| `selective-synthesis-kodak-dev-20261111-s2` | `9769bd9792248d6d70f1ed3a8c5498bd908dd644554e9c5e360d93a6e2815749` | 33.9683% |
| `selective-synthesis-kodak-dev-20261111-s3` | `8719626d2caf31b8eb6d4e37ebcb25eec877559f786ed176857ad4e3077ebc9e` | 33.9687% |

## Tuned FP32 control (added 2026-11-11, weakens the result above)

**Correction (2026-11-11, later the same day): every "channels-last" row in this section is really TF32.** The control module wrapped its call in `torch.backends.cudnn.flags(...)`, whose default is `allow_tf32=True`, so those FP32 convolutions ran with TF32 arithmetic while the exact decoder keeps TF32 disabled. A direct check on real kodim01 latents (one image, 20 timed calls, development only) separates the two: FP32 70.56 ms; FP32 with TF32 22.78 ms; FP32 channels-last without TF32 74.63 ms; FP32 channels-last with TF32 22.82 ms; FP16 13.03 ms. Memory layout contributes nothing; TF32 is the whole gain. The timings and pixel changes below are valid measurements of **TF32 synthesis (with channels-last layout)**, not of a layout change, and TF32 is a reduced-precision mode like FP16, not an exact one. The "FP16 channels-last" rows also ran under those flags, which do not affect FP16 arithmetic. The scripts are left as run because the raw reports record their hashes; `hpcm_research/synthesis.py` now names the variant `tf32` and drops channels-last. The first full-Kodak evaluation attempt, `results/selective-exactness-kodak-base-mse-20261111-s1`, was stopped after two images when its true channels-last variant showed no speedup; it is marked aborted and excluded.

The 33.97% figure compares FP16 synthesis with FP32 synthesis in the default memory layout. A channels-last FP32 copy of `g_s`, with every entropy path unchanged, recovers most of that gain. Three fresh processes, same six development photographs, complete decode, 60 timed samples per variant per image in 12 rotating rounds, same-session upstream/native-serial/native-overlap controls, exact symbols/indices/latents for every variant:

| Variant | Median reduction vs native overlap | Process range | Max pixel change (8-bit levels) | Worst PSNR change |
| --- | ---: | ---: | ---: | ---: |
| FP32 synthesis, channels-last | 28.0508% | 28.0146–28.0954% | 0.244 | -0.000257 dB |
| FP16 synthesis, default layout | 34.0001% | 33.9926–34.0453% | 0.459 | -0.000287 dB |
| FP16 synthesis, channels-last | 34.0064% | 33.9846–34.0237% | 0.483 | -0.000281 dB |

Against the channels-last FP32 control, FP16 reduces complete decode latency by a median **8.27%** (range 8.2687–8.3044%; FP16 channels-last 8.30%, range 8.1902–8.3237%). That is below the 15% gate when the gate is judged against a tuned control. Channels-last FP32 output is not bit-identical to default FP32 output either, so it is also a reconstruction-changing variant. Isolated synthesis in three further processes: FP32 70.3–70.9 ms, FP32 channels-last 22.5–22.8 ms, FP16 13.0–13.1 ms; cuDNN autotuning adds about 0.5 ms.

Scope is unchanged: six development images, one checkpoint, one GPU; not reporting-set evidence. Scripts: `scripts/probe_decode_channels_last.py`, `scripts/probe_synthesis_tuned_fp32.py`. Raw: `results/decode-channels-last-kodak-dev-20261111-s1..s3` and `results/synthesis-tuned-fp32-kodak-dev-20261111-s3..s5`; `-s1` and `-s2` of the latter were interrupted, are marked `aborted.json` and are excluded.

## Released Base MSE rates on full Kodak (2026-11-11/12, three processes)

Three fresh processes each ran all six released HPCM-Base MSE checkpoints on all 24 Kodak photographs: real encode, saved file, reread, exact audit of upstream/native-serial/native-overlap, entropy audit (12 symbol/index vectors and latents identical) of TF32 and FP16 synthesis, then 10 warmups and 25 timed complete decodes per variant per image in five rotating rounds, each timed output checked after its timer. 54,000 timed decodes in total. Saved files are byte-identical across processes. Median and range across processes of the per-process geometric-mean paired reduction; not a confidence interval. Development is the fixed six-image split, reporting the fixed 18; the reporting images have been seen before and are not a blind test.

| Lambda | Mean bpp (complete file) | Mean PSNR dB | Reporting: overlap vs serial | Reporting: TF32 vs overlap | Reporting: FP16 vs overlap | Reporting: FP16 vs TF32 | Development: TF32 vs overlap | Development: FP16 vs overlap | Worst PSNR change, TF32 / FP16 (dB, any image) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0018 | 0.1235 | 29.41 | 0.73% (0.71–0.80) | 28.05% (28.01–28.05) | 34.06% (34.05–34.09) | 8.38% (8.35–8.40) | 28.34% (28.34–28.51) | 34.38% (34.37–34.53) | -0.00007 / -0.00121 |
| 0.0035 | 0.1780 | 30.76 | 0.84% (0.78–0.90) | 28.07% (28.02–28.07) | 34.01% (33.95–34.09) | 8.26% (8.23–8.36) | 28.34% (28.33–28.36) | 34.33% (34.29–34.33) | -0.00039 / -0.00058 |
| 0.0067 | 0.2752 | 32.41 | 0.94% (0.87–0.97) | 28.05% (28.04–28.08) | 34.04% (34.03–34.05) | 8.32% (8.29–8.34) | 28.24% (28.23–28.38) | 34.29% (34.21–34.33) | -0.00038 / -0.00047 |
| 0.013 | 0.4149 | 34.22 | 1.08% (1.06–1.11) | 28.04% (28.00–28.06) | 34.05% (34.00–34.08) | 8.35% (8.34–8.36) | 28.35% (28.25–28.36) | 34.35% (34.30–34.37) | -0.00052 / -0.00098 |
| 0.025 | 0.5921 | 36.04 | 1.23% (1.18–1.34) | 28.02% (28.01–28.04) | 34.01% (33.98–34.02) | 8.29% (8.29–8.36) | 28.28% (28.17–28.37) | 34.23% (34.18–34.30) | -0.00042 / -0.00100 |
| 0.0483 | 0.8232 | 37.79 | 1.44% (1.40–1.57) | 28.01% (28.01–28.02) | 34.00% (33.96–34.01) | 8.32% (8.24–8.34) | 28.29% (28.26–28.32) | 34.24% (34.18–34.31) | -0.00009 / -0.00183 |

No image regressed for any comparison in any process. Complete native-overlap decode time is nearly independent of rate (process medians 165.4–166.6 ms from 0.12 to 0.82 bpp), so the synthesis savings are flat across the rate series while the overlap gain over the serial control grows from about 0.7% to 1.4%. The largest pixel change is 0.40 of an 8-bit level for TF32 and 0.57 for FP16, so a few saved PNG pixels can round differently; PNG parity and MS-SSIM were not measured. The evaluation ran on uncommitted research code; each report records the file hashes. One GPU, one model family, MSE checkpoints only.

Script: `scripts/evaluate_selective_exactness.py`. Raw: `results/selective-exactness-kodak-base-mse-20261111-s2`, `-s3`, `-s4` (`-s1` aborted, excluded). Aggregate and its one-off analysis source: `results/selective-exactness-kodak-base-mse-repeats-20261111.json`, `results/analyze-selective-exactness-kodak-base-mse-20261111.py`.

## Generic runtime candidates: coverage and entropy audit (2026-11-20, one process)

`scripts/audit_generic_candidates.py` ran every candidate in `hpcm_research/variants.py` on all 24 Kodak photographs for HPCM-Base MSE 0.0067 and CompressAI bmshj2018-hyperprior quality 6. Each photograph was encoded for real, saved, reread and decoded exactly, then decoded by each candidate with audit.

A candidate is valid only if, for every file, all 12 residual-symbol and table-index vectors (CompressAI: hyper, indexes and symbols) and the latents equal the exact decoder, and its plain decode reproduces the audited pixels. It must also not fall back silently to eager execution: `Candidate` records every dynamo recompile-limit hit (both `cache_size_limit` and `accumulated_cache_size_limit`) structurally, and from the first hit on no image of that candidate counts as valid. For a decode that raised, the first differing step comes from a diagnostic rerun that records table indices. Every compiled variant used defaults: inductor default mode, `dynamic=False`, and dynamo `cache_size_limit` 8. Entropy networks stayed FP32 with TF32 off, except in `whole-tf32`.

This is an audit, not a performance result. Setup is construction time plus the first audited decode of each orientation (512x768 / 768x512), which includes lazy compilation.

| Candidate | Converts | HPCM valid? | HPCM failure / coverage | HPCM setup ms | CompressAI valid? |
| --- | --- | --- | --- | ---: | --- |
| whole-tf32 | all decode networks incl. entropy, eager TF32 | **no**, 24/24 | step 1 table indices (h_s output); the native coder then raises | 0 + 77/32 | **no**, 24/24 (indexes) |
| whole-channels-last | all decode networks, channels-last FP32 | **no**, 24/24 | first differing indices between steps 5 and 11, or the latents | 13 + 251/167 | yes |
| compile-entrypoint | complete `model.decompress` incl. native entropy calls | **no**, 24/24 | 122 graphs, 56 graph breaks (native `CdfTable` calls, `NativeRuntime`, `nonzero`/`masked_select`, `view` on FakeTensor); 7 images differ (steps 5, 7, 11 or the latents); 5 cache-limit hits by the 8th image, after which the remaining 17 images ran partly eagerly and do not count | 988 + 8349/3368 | not applicable (decode is session code) |
| compile-neural | neural partitions, eager native entropy | **no**, 24/24 | 24 graphs, 0 breaks; indices differ from step 3 on, or the latents; 1 cache-limit fallback | 8 + 2530/2168 | yes |
| tensorrt-entrypoint | complete entrypoint via `torch.compile(backend="tensorrt")` | **no**, 24/24 | TensorRT builder fails (below); 9 graph breaks; then eager fallback | 0 + 322/149 | not applicable |
| tensorrt-neural | TensorRT neural partitions with the original CPU entropy coder | **no** | builder fails; no engine built | 1 + 529/383 | no (builder fails) |
| eager-g_s-tf32 | terminal g_s, TF32 | yes | max 0.40/255; worst PSNR change -0.00038 dB | 5 + 246/232 | yes |
| eager-g_s-fp16 | terminal g_s, FP16 | yes | max 0.55/255; worst -0.00047 dB | 5 + 295/209 | yes |
| channels-last-g_s | terminal g_s, channels-last FP32 | yes | max 0.00036/255, identical on 6 of 24 images (corrected 2026-11-20 from the raw record) | 5 + 343/326 | yes |
| compile-g_s-fp32 | terminal g_s, torch.compile FP32 | yes | 2 graphs, 0 breaks, no fallback; max 0.00036/255, identical on 6 of 24 (corrected 2026-11-20) | 1 + 849/1059 | yes |
| compile-g_s-tf32 | terminal g_s, torch.compile TF32 | yes | 2 graphs, 0 breaks, no fallback; max 0.35/255; worst -0.00041 dB | 5 + 759/749 | yes |
| compile-g_s-fp16 | terminal g_s, torch.compile FP16 | yes | 2 graphs, 0 breaks, no fallback; max 0.55/255; worst -0.00041 dB | 6 + 887/775 | yes |
| tensorrt-g_s-fp32 / -tf32 / -fp16 | terminal g_s, TensorRT | **no** | builder fails | 0–6 + ~0.9 s | no (builder fails) |

On this GPU, generic whole-decoder TF32, channels-last and compilation break HPCM's entropy exactness. They also produce different decisions or latents, and the native coder rejects the stream in most of those cases. CompressAI's simpler hyperprior tolerates channels-last and inductor compilation of `h_s` on these 24 files, but not TF32.

The whole-entrypoint compile does not stay compiled. The 12 entropy steps call the same helpers with different shapes and dtypes, and each decode creates new native adapter objects. Dynamo therefore recompiles until the cache limit, then silently runs those frames eagerly. The first audit run (`results/generic-candidates-kodak-20261120`) did not detect this. The second (`-v2`) detected it only from log text and still marked later images valid. Both are kept and marked superseded.

The strongest working generic baselines are terminal-g_s only: `compile-g_s-fp16` and `compile-g_s-tf32`, with eager TF32/FP16 close behind. These are the same partition as the claim under evaluation. A development-only single-photograph check (kodim01, 10 alternating samples) gave HPCM medians of 102 ms (compile FP16), 112 ms (compile TF32), 104 ms (eager FP16) and 113 ms (eager TF32), against 164–169 ms for exact native overlap. This is not a performance result; the timed comparison belongs in the full evaluation.

TensorRT 10.3 installed, but no engine could be built. Its `libnvinfer_builder_resource.so.10.3.0` requests an executable stack, which glibc 2.44 refuses to load (`results/research-environment-20261120-tensorrt/execstack-note.md`). Every TensorRT row is therefore a build failure on this host, not evidence about TensorRT's numerics or speed. During diagnosis, one unrecorded scratch run relaxed a loader security check (`GLIBC_TUNABLES=glibc.rtld.execstack=2`) and got past this builder error. No raw record of it was kept, so it supports no claim about TensorRT numerics, entropy exactness or speed. Relaxing that check is pending a user decision; until then TensorRT stays a build failure here.

Peak memory is the PyTorch allocator peak since the candidate started and includes the session and reference decodes (HPCM 0.6–1.0 GiB; TensorRT export attempts up to 2.2 GiB). Raw data: `results/generic-candidates-kodak-20261120-v3/` (per-candidate JSON with per-image records, graph-break reasons, fallback messages and logged TensorRT errors). One process, one GPU, one checkpoint per family.

## Cross-device decoding on the laptop (2026-11-20, one process per leg, incomplete)

The laptop RTX 3070 encoded all 24 Kodak photographs with HPCM-Base and HPCM-Large at λ 0.0067, and with CompressAI qualities 1 and 6. Each encode produced saved files and the encoder's record of every symbol, index and latent: `results/cross-device-encode-laptop-20261120`. Those fixed files were then decoded again and compared exactly.

| Leg | HPCM-Base | HPCM-Large | CompressAI q1 | CompressAI q6 |
| --- | --- | --- | --- | --- |
| GPU → same GPU (control), exact decoders | 24/24 | 24/24 | 24/24 | 24/24 |
| GPU → laptop CPU, exact decoders | **0/24** | **0/24** | 6/24 | not finished |

On the CPU, every HPCM file diverges in its table indices at steps 1–7, and the native coder then reports a corrupt stream. Every generic and terminal-synthesis candidate fails the same way, because nothing downstream can recover once the indices differ.

Exact entropy decoding is therefore a same-device property here. FP32 arithmetic on a different device does not reproduce the encoder's decisions, which is the boundary the protocol warned about. The CompressAI passes show that the CPU decode path itself works. However, a CPU-encode/CPU-decode control was not run, so a CPU-path artifact is not formally excluded.

What was not run:
- The CompressAI q6 CPU leg stopped when the session ended.
- The Colab T4 leg (`results/cross-device-bundle-20261120`) was deferred when the project moved to parallel decoding.

Raw records: `results/cross-device-decode-laptop-cuda-20261120/report.json` and `results/cross-device-decode-laptop-cpu-20261120/partial.json` (partial). Script: `scripts/cross_device_exactness.py`.

## Limits and next evaluation

This passes the cheap hypothesis test. It does not establish that selective optimization beats channels-last, `torch.compile` or TensorRT, and the entropy/synthesis separation itself is not established as novel. See [the formal boundary, prior-art notes and evaluation protocol](selective-exactness-protocol.md).

Outstanding: all released HPCM rates, another model family, full-dataset performance on Kodak/CLIC/Tecnick, RD curves and BD-rate, whole-decoder generic baselines, and a second device. Only one checkpoint is local; Tecnick, CompressAI and TensorRT are absent. (Since 2026-11-20, the generic baselines have been audited above. TensorRT is installed but cannot build engines on this host.) The user confirmed no second GPU/host is available currently. Cross-device bitstream interoperability remains untested; preserving FP32 alone does not guarantee it. Do not infer renewed stream-allocation headroom before measuring the new device.

No Git push is requested. The user clarified that downloads and package installation for the wider evaluation are authorized. Raw results and saved files are ignored by Git and stay local; commits preserve the experiment source, test and documentation, not an off-disk backup of measurement artifacts.
