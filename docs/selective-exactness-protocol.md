# Selective exactness: hypothesis and evaluation boundary

Status: the development gate passed in three fresh processes; see [the measured evidence](selective-exactness-evidence.md). The broader research evaluation below remains pending.

## The claim to test

For the fixed HPCM stream, preserve all entropy decisions and decoded latents, while allowing a measured distortion change in terminal synthesis. Compare this partition with the strongest valid generic optimizations. A faster synthesis kernel alone is not evidence of a faster complete decoder, and a precision partition alone is not a novelty claim.

The user-selected decision gate is roughly 15% lower total decode latency on Kodak development IDs 01–06. Use 15% as the explicit threshold, measured against the current native-overlap decoder in the same process; also retain upstream and native-serial controls. If it fails, stop; the user specified no fallback. No remote publication is requested at present.

## Reframing after the tuned FP32 control (2026-11-11, user decision; corrected the same day)

The 15% gate passed against the default FP32 decoder (33.97%), but FP16 saves only 8.27% against a faster FP32 synthesis control that itself saves 28.05% with every entropy decision unchanged; see [the evidence](selective-exactness-evidence.md). That control was first described as channels-last. It is actually **TF32**: `torch.backends.cudnn.flags()` enables TF32 by default, and channels-last alone gives no speedup. The user chose to continue with a reframed claim instead of stopping.

**Claim under evaluation:** keep the entire entropy path exact, with TF32 disabled there, and treat terminal synthesis as free to use reduced-precision arithmetic. The variants are TF32 synthesis (FP32 weights, TF32 convolutions) and FP16 synthesis. Both change pixels slightly and each reports its own distortion change. FP16 is reported against native overlap and as its increment over TF32; every comparison keeps native overlap, TF32 and FP16 in the same session.

The formal boundary and required evaluation below are unchanged. Nothing here is a reporting-set or cross-rate result yet.

## Formal boundary

Let B be an immutable valid compressed file, C the entropy tables and model parameters, and E(B; C) the entropy decoder, yielding latent Y and transcript T = ((I_0, R_0), ..., (I_11, R_11)). Each I is the complete table-index vector, and each R is the actual decoded residual-symbol vector. The reconstructed image is X = crop(clamp(S(Y))).

If S' is called only after E completes, reads Y without mutating it or C, and cannot change E's state, replacing S with S' leaves (T, Y) unchanged. This follows from the absence of a dependency from S back to E, not from empirical similarity of X and X'. The implementation must verify these assumptions. It does not guarantee finite pixels, absence of runtime failures, perceptual quality, or bit-identical output images.

The minimal entropy requirement is identical discrete coding decisions (CDFs, indices, offsets, symbol order, coder state). Every floating-point intermediate need not be identical if those decisions can be proven unchanged. This experiment adopts the stronger, conservative policy of leaving the entire entropy path untouched and requiring exact residuals, indices, and latents.

| Region in pinned HPCM-Base | Role | Policy |
| --- | --- | --- |
| Hyperlatent CDFs, `build_indexes_z`, native rANS, `means_hyper` | Decode z and reconstruct inputs to the hyperprior | Preserve |
| `h_s` | Hyperprior synthesis predicts y distribution parameters | Preserve; this is entropy-critical despite its synthesis name |
| `y_spatial_prior_adaptor_list_s1/s2/s3`, `y_spatial_prior_s1_s2`, `y_spatial_prior_s3`, `adaptive_params_list` | Conditional priors | Preserve |
| `attn_s1/s2/s3`, `context_net`, masking, means addition, reconstruction and scale-to-index operations | Progressive fusion and future coding decisions | Preserve |
| `quantized_cdf_y/z`, lengths, offsets, decoder state and stream ordering | Discrete entropy semantics | Preserve |
| `g_s` | Terminal image synthesis after all 12 entropy calls | FP16 copy is the experimental candidate |
| Clamp, crop, PNG rounding | Image output; no entropy consumers | Measure quality; keep original output conventions |
| `g_a`, `h_a`, encoder quantization and encoding | Produce the immutable reference file | Preserve encoder and checkpoint |

Source anchors: `third_party/lic-hpcm/src/models/HPCM_Base.py` (`compress`, `decompress`, `decompress_hpcm`), `hpcm_codec/session.py`, and `hpcm_bench/validation.py`. The upstream checkout remains immutable.

The proof is specific to this dependency graph. A codec with pixel feedback, shared mutable synthesis state, inter-frame references, or synthesis-driven progressive decisions needs a new analysis. FP32 entropy execution on a second device does not by itself guarantee cross-device stream interoperability.

## Cheap experiment

`scripts/probe_synthesis_fp16.py` is a development-only spike, separate from the supported codec. It deep-copies only `g_s`, casts that copy to FP16, and casts the FP32 latent at its input and the output back to FP32. Casting costs are inside the timers. The checkpoint on disk and exact model remain unchanged.

For every development photograph: verify hashes and native resolution; encode and audit against the encoder; persist and reread the compressed file; compare upstream/native controls exactly; compare the half-synthesis decoder's complete residual/index transcript and latent exactly. Check unclamped output finiteness. Report RGB PSNR against the source before PNG rounding, PSNR delta, maximum pixel change, and unchanged file bytes.

Measure isolated FP32/FP16 synthesis with 10 warmups and 20 samples each (four alternating rounds), then complete upstream/native-serial/native-overlap/selective-FP16 decoding with 10 warmups and 40 samples each (eight rotating rounds). Validate each timed output after the timer. Use synchronized wall-clock timings, raw samples, source snapshots and environment/native/checkpoint digests. Repeat successful development measurements in fresh processes; report per-process paired ratios and their range, without treating inner samples as independent runs. This six-image probe is not full-manifest integration or reporting-set evidence.

If the gate passes, perturb actual synthesis outputs during full-manifest real-file decoding and assert all symbols, indices and latents unchanged, the reconstruction changed, and exact decoding restored afterward. Run the explicit fail-closed integration command. Never substitute fake native decoder outputs.

## Evaluation required before a research claim

1. Preserve this single-checkpoint experiment. Add a separately versioned registry and codec variant for other released checkpoints; do not relax the public fixed-checkpoint guard. The pinned upstream README lists six MSE and six MS-SSIM rates for each of HPCM-Base and HPCM-Large. Reconcile the current release inventory, including additional ablation checkpoints, before claiming all released models. Hash each checkpoint and compare each candidate against its own unchanged reference.
2. Add a genuinely different family (a hyperprior/Cheng-style CompressAI model is a candidate), using actual saved bitstreams and native entropy coding. HPCM-Large alone is not the required second family. Choose and freeze a supported release/checkpoint inventory before measurements.
3. Use all 24 Kodak images, the full CLIC professional validation corpus, and the full declared Tecnick set at native resolution. The current CLIC evaluator intentionally uses only eight selected images; it must never be relabeled as the full corpus. Keep development and reporting records distinct and disclose earlier reporting exposure. Account for padding/cropping in both latency and pixel counts.
4. For every rate, record actual payload and container bits per original pixel and source-image PSNR; additionally evaluate MS-SSIM for the appropriate checkpoints. Generate RD curves and BD-rate over the common quality interval, stating interpolation and aggregation. Identical file sizes do not imply zero BD-rate when distortion changes. One checkpoint cannot establish BD-rate. Separate MSE and MS-SSIM model series.
5. Repeat same-session rotated comparisons on the RTX 3070 Laptop GPU and an available faster desktop GPU. Record UUID, clocks/power observations, CPU, runtime, precision flags and peak memory. Measure the CPU entropy share again; do not infer stream-allocation headroom from the GPU name. The user confirmed that no second device/host is available at present; this requirement remains pending.
6. Compare eager, channels-last, `torch.compile`, and TensorRT using equivalent tuning budgets and precision settings, plus selective versions. Attempt the complete decoder entrypoint; report graph breaks, unsupported CPU/native entropy operations, fallback coverage, compilation cost and steady-state timing. TensorRT neural partitions with the original CPU entropy coder are a practical baseline and must be labeled as such. Do not claim a complete TensorRT conversion when only `g_s` is converted. Require original-stream entropy correctness before assigning a baseline a valid speedup. Record whole-decoder failures as failures; also compare the strongest working configuration to avoid a straw-man baseline. Separate encoder-matched re-encoding experiments from unchanged-stream comparisons.

## Prior-art caution

The entropy/synthesis distinction is not established here as novel. [Koyuncu et al., Device Interoperability for Learned Image Compression with Weights and Activations Quantization (2022)](https://arxiv.org/abs/2212.01330) explicitly targets entropy networks for cross-platform correctness. [Flexible Mixed Precision Quantization for Learned Image Compression (2025)](https://arxiv.org/abs/2506.01221) is relevant adjacent work requiring a full methodological comparison. The [official HPCM implementation](https://github.com/lyq133/LIC-HPCM) already exposes a terminal `g_s` in its decode graph.

The potential finding is a measured correctness/quality/runtime tradeoff across models and devices, and an advantage over strong generic baselines. It remains a hypothesis until the evaluation above supports it.
