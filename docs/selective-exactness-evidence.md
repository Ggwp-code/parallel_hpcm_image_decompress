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

The 33.97% figure compares FP16 synthesis with FP32 synthesis in the default memory layout. A channels-last FP32 copy of `g_s`, with every entropy path unchanged, recovers most of that gain. Three fresh processes, same six development photographs, complete decode, 60 timed samples per variant per image in 12 rotating rounds, same-session upstream/native-serial/native-overlap controls, exact symbols/indices/latents for every variant:

| Variant | Median reduction vs native overlap | Process range | Max pixel change (8-bit levels) | Worst PSNR change |
| --- | ---: | ---: | ---: | ---: |
| FP32 synthesis, channels-last | 28.0508% | 28.0146–28.0954% | 0.244 | -0.000257 dB |
| FP16 synthesis, default layout | 34.0001% | 33.9926–34.0453% | 0.459 | -0.000287 dB |
| FP16 synthesis, channels-last | 34.0064% | 33.9846–34.0237% | 0.483 | -0.000281 dB |

Against the channels-last FP32 control, FP16 reduces complete decode latency by a median **8.27%** (range 8.2687–8.3044%; FP16 channels-last 8.30%, range 8.1902–8.3237%). That is below the 15% gate when the gate is judged against a tuned control. Channels-last FP32 output is not bit-identical to default FP32 output either, so it is also a reconstruction-changing variant. Isolated synthesis in three further processes: FP32 70.3–70.9 ms, FP32 channels-last 22.5–22.8 ms, FP16 13.0–13.1 ms; cuDNN autotuning adds about 0.5 ms.

Scope is unchanged: six development images, one checkpoint, one GPU; not reporting-set evidence. Scripts: `scripts/probe_decode_channels_last.py`, `scripts/probe_synthesis_tuned_fp32.py`. Raw: `results/decode-channels-last-kodak-dev-20261111-s1..s3` and `results/synthesis-tuned-fp32-kodak-dev-20261111-s3..s5`; `-s1` and `-s2` of the latter were interrupted, are marked `aborted.json` and are excluded.

## Limits and next evaluation

This passes the cheap hypothesis test. It does not establish that selective optimization beats channels-last, `torch.compile` or TensorRT, and the entropy/synthesis separation itself is not established as novel. See [the formal boundary, prior-art notes and evaluation protocol](selective-exactness-protocol.md).

Outstanding: all released HPCM rates, another model family, full-dataset performance on Kodak/CLIC/Tecnick, RD curves and BD-rate, whole-decoder generic baselines, and a second device. Only one checkpoint is local; Tecnick, CompressAI and TensorRT are absent. The user confirmed no second GPU/host is available currently. Cross-device bitstream interoperability remains untested; preserving FP32 alone does not guarantee it. Do not infer renewed stream-allocation headroom before measuring the new device.

No Git push is requested. The user clarified that downloads and package installation for the wider evaluation are authorized. Raw results and saved files are ignored by Git and stay local; commits preserve the experiment source, test and documentation, not an off-disk backup of measurement artifacts.
