# Exact GPU decoding: repeated baseline closeout

Status: three complete, independently validated sessions per dataset. This is a modest engineering result, not a new research finding. No CUDA Graph or selective-precision performance claim is made here.

## Frozen comparison

All six accepted sessions use source revision `415fdb0a9afafc589b38d0db343cb4058df56901`, the fixed HPCM-Base MSE 0.0067 checkpoint, and the RTX 3070 Laptop GPU. The checkpoint SHA-256 is `72ebae1ad25bc895d48f958847d867d5a6779a6738989bb69dc2a6d32d83e379`. The repeat analyzer requires matching hardware, native binaries, source snapshots, numerical settings, thread counts, manifests and environment. In particular, `OMP_WAIT_POLICY=PASSIVE` and `OMP_DYNAMIC=FALSE` are retained.

Each photo is loaded at native resolution, encoded, persisted, reread, and audited against the reference. Every session has upstream, binary native serial and native overlap controls, ten warmups per variant, six rotating rounds of five synchronized decodes, and exact checks after every timer. Each complete Kodak session covers all 24 images and 2,160 timed outputs; each CLIC session covers the fixed eight-image selection and 720 timed outputs. Across accepted sessions: 8,640 exact timed reconstructions.

CLIC session 3 from the original series ended after six of eight images without a final report. It remains preserved and excluded. The first 2026-11-11 rerun used unset OpenMP variables and was deliberately stopped (exit 130); its `aborted.json` explains the exclusion. The accepted replacement is `results/exact-gpu-baseline-clic-s3-rerun-20261111-v2`. No partial sessions are spliced together.

## Repeated results

For each photo, divide the control median by the candidate median; take the geometric mean within each split and session. Report the median and observed range across three independent processes. Convert a ratio r to latency reduction as `100 * (1 - 1/r)`. Inner timing samples are not independent sessions; the range below is not a confidence interval.

| Dataset | Split | Comparison | Median latency reduction | Session range |
| --- | --- | --- | ---: | ---: |
| Kodak | development (6 images) | Native serial / upstream | 4.4300% | 4.3700–4.4321% |
| Kodak | development (6 images) | Native overlap / upstream | 5.1549% | 5.0754–5.1753% |
| Kodak | development (6 images) | Native overlap / native serial | 0.7586% | 0.7376–0.7778% |
| Kodak | reporting (18 images) | Native serial / upstream | 4.2646% | 4.2076–4.4026% |
| Kodak | reporting (18 images) | Native overlap / upstream | 5.0126% | 4.9457–5.0279% |
| Kodak | reporting (18 images) | Native overlap / native serial | 0.7973% | 0.5681–0.8404% |
| CLIC | development (2 images) | Native serial / upstream | 2.6226% | 2.3426–2.6672% |
| CLIC | development (2 images) | Native overlap / upstream | 3.0063% | 2.8411–3.1685% |
| CLIC | development (2 images) | Native overlap / native serial | 0.5150% | 0.2244–0.6796% |
| CLIC | reporting (6 images) | Native serial / upstream | 3.5328% | 3.5076–3.6043% |
| CLIC | reporting (6 images) | Native overlap / upstream | 4.5811% | 4.4236–4.5928% |
| CLIC | reporting (6 images) | Native overlap / native serial | 1.0133% | 0.9492–1.0988% |

## Regressions and limits

- Kodak development: 0 image/comparison combinations regressed in at least one session.
- Kodak reporting: 0 image/comparison combinations regressed in at least one session.
- CLIC development: 0 image/comparison combinations regressed in at least one session.
- CLIC reporting: 0 image/comparison combinations regressed in at least one session.

Kodak reporting is the fixed 18-image split. CLIC reporting is six of eight preselected native-resolution photographs, not the full 41-photo professional validation corpus. These reporting images have been observed historically and are not untouched blind tests. Results cover one bitrate, model family and laptop GPU. The modest overlap gain versus the strong serial control is the relevant incremental result; the larger upstream comparison includes native-coder engineering.

## Evidence and reproduction

Raw samples, saved compressed files, source snapshots, setup metadata and final guarded reports remain in the original `results/exact-gpu-baseline-*` directories. The validated aggregate JSON files are `results/exact-gpu-kodak-repeats-20261111.json` and `results/exact-gpu-clic-repeats-20261111.json`. Results are ignored by Git and remain local; this documentation commit is not an off-disk artifact backup. The user explicitly requested keeping the work offline, so no push was attempted.

```bash
OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE .venv/bin/python -m hpcm_bench.native_evaluate --dataset clic --output results/exact-gpu-baseline-clic-s3-rerun-20261111-v2
.venv/bin/python scripts/analyze_codec_repeats.py --dataset kodak --runs results/exact-gpu-baseline-kodak-s1 results/exact-gpu-baseline-kodak-s2 results/exact-gpu-baseline-kodak-s3 --output results/exact-gpu-kodak-repeats-20261111.json
.venv/bin/python scripts/analyze_codec_repeats.py --dataset clic --runs results/exact-gpu-baseline-clic-s1 results/exact-gpu-baseline-clic-s2 results/exact-gpu-baseline-clic-s3-rerun-20261111-v2 --output results/exact-gpu-clic-repeats-20261111.json
```

These are the commands used; use fresh output names for another execution. The evaluator and analyzer refuse overwriting their output. The analyzer verifies every saved file, source snapshot, encoder audit, raw round and final provenance guard.

Accepted final-report SHA-256 identities:

| Session | Report SHA-256 |
| --- | --- |
| `exact-gpu-baseline-kodak-s1` | `8e76a7e9067308d4479b0586a6b2cc7deb345673a0d3a4fdf8b66533e814838c` |
| `exact-gpu-baseline-kodak-s2` | `e17ec4ac4291bcfbf94a17461794c65557e64d7fb8aa4475d4b700739ab8fed3` |
| `exact-gpu-baseline-kodak-s3` | `7d7313761d11844bbf778aa7e9e497834fa62cb66242e2e9789ecdc209a05a69` |
| `exact-gpu-baseline-clic-s1` | `130ccc06152a40a09af9d6ed6623f3f99435423ea74bedd9eb197b5bde87574c` |
| `exact-gpu-baseline-clic-s2` | `ce013e253564898e6513bf1e6e161c72e85688548b3cc8b508c94c2395c0041c` |
| `exact-gpu-baseline-clic-s3-rerun-20261111-v2` | `e6a18c32c705f93b2fc796b723d11e3f418e1c701b4c93f47215b230ab6cb597` |

The closeout verified all 334 archived baseline artifacts unchanged and passed all 51 unit tests. GPU integration validation is recorded separately with the subsequent synthesis experiment; no runtime source was modified for this closeout.

## Next hypothesis

The requested next step is a development-only FP16 terminal-synthesis probe, gated on approximately 15% lower total decode latency with measured PSNR change. It must preserve entropy symbols, table indices and latent tensors while allowing reconstruction differences. See [the selective-exactness protocol](selective-exactness-protocol.md). The unmeasured CUDA Graph candidate from the earlier feasibility discussion is not promoted.
