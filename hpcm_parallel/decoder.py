"""Re-entrant HPCM decoding: upstream decompress with all state kept per call.

Mirrors HPCM_Base.decompress / decompress_hpcm (third_party/lic-hpcm) in the
native-overlap order without patching the model or the entropy module, so
calls may run concurrently. B=1 reproduces session.decode exactly.

One decode at a time per model: do not run two ParallelDecoder instances, or session.decode/encode_file, concurrently on the same model.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import sys
import time

import numpy as np
import torch

from hpcm_bench.baseline import crop_image
from hpcm_bench.bitstream import unpack_bitstream


class _Stream:
    """One rANS payload with the consumption checks of native_backend.Adapter."""

    def __init__(self, runtime, payload, kind):
        signature = tuple(tuple(runtime.buffers[f'{name}_{kind}'].shape)
                          for name in ('quantized_cdf', 'cdf_length', 'offset'))
        self.table, self.maximum = runtime.tables[signature]
        self.decoder = runtime.backend.Decoder(payload)
        self.calls = 0

    def decode(self, indexes):
        self.calls += 1
        if self.calls > self.maximum:
            raise RuntimeError('Too many entropy stages consumed')
        values = self.decoder.decode(indexes, self.table)
        if self.calls == self.maximum and not self.decoder.finished():
            raise RuntimeError('HPCM entropy stream not fully consumed')
        return values


def decode_batch(session, blobs, *, audit=False, timeline=None):
    """Decode same-padded-shape files in lock-step; one result dict per blob, in order."""
    model, runtime = session.model, session.runtime
    if ('_hpcm_execution_variant' in model.__dict__
            or '_hpcm_native_backend' in sys.modules['src.entropy_models'].__dict__):
        raise RuntimeError('A session decoder patch is active; decode_batch needs the unpatched model')
    encoded = [unpack_bitstream(bytes(blob), session.checkpoint_sha256) for blob in blobs]
    if len({item['padded_hw'] for item in encoded}) != 1:
        raise ValueError('A lock-step batch needs one or more files with the same padded shape')
    batch = len(encoded)
    mains = [_Stream(runtime, item['strings'][0], 'y') for item in encoded]
    hypers = [_Stream(runtime, item['strings'][1], 'z') for item in encoded]
    device = model.quantized_cdf_z.device
    steps = [[] for _ in encoded]
    cursor = time.monotonic_ns()

    def mark(phase):
        nonlocal cursor
        if timeline is not None:
            now = time.monotonic_ns()
            timeline.extend((phase, b, cursor, now) for b in range(batch))
            cursor = now

    def rans_one(job):
        b, stream, indexes = job
        start = time.monotonic_ns()
        values = stream.decode(indexes)
        if timeline is not None:
            timeline.append(('rans', b, start, time.monotonic_ns()))
        return values

    def symbols(streams, host, phase):
        # host: int32 CPU indexes of the whole batch, already copied from the device.
        nonlocal cursor
        mark(phase)
        jobs = [(b, streams[b], host[b].reshape(-1).numpy()) for b in range(batch)]
        values = [rans_one(jobs[0])] if pool is None else list(pool.map(rans_one, jobs))
        cursor = time.monotonic_ns()
        flat = values[0] if batch == 1 else np.concatenate(values)
        decoded = torch.tensor(flat, device=device, dtype=torch.float32).reshape(host.size())
        if audit:
            for b in range(batch):
                steps[b].append((decoded[b].reshape(-1).cpu().int().clone(), host[b].reshape(-1).clone()))
        return decoded

    with torch.inference_mode(), (ThreadPoolExecutor(batch) if batch > 1 else nullcontext()) as pool:
        # HPCM_Base.decompress
        output_size = (batch, model.scales_hyper.size(1), *encoded[0]['shape'])
        z_res_hat = symbols(hypers, model.build_indexes_z(output_size), 'hyper')
        z_hat = z_res_hat + model.means_hyper
        # h_s and g_s outputs depend on batch size on this GPU (lock-step audit), so they run per item.
        params = model.h_s(z_hat) if batch == 1 else torch.cat([model.h_s(z_hat[b:b + 1]) for b in range(batch)])
        y_hat = _decompress_hpcm(model, params, lambda host, phase: symbols(mains, host, phase))
        latents = [y_hat[b:b + 1].clone() for b in range(batch)] if audit else None
        x_hat = model.g_s(y_hat) if batch == 1 else torch.cat([model.g_s(y_hat[b:b + 1]) for b in range(batch)])
        x_hat = x_hat.clamp_(0, 1)
        if timeline is not None:
            torch.cuda.current_stream().synchronize()  # end synthesis when its kernels finish, not when launched
        mark('synthesis')

    return [{'image': crop_image(x_hat[b:b + 1], item['original_hw']),
             'evidence': {'steps': steps[b], 'latents': latents[b], 'reconstruction': x_hat[b:b + 1]} if audit else None}
            for b, item in enumerate(encoded)]


def _decompress_hpcm(model, common_params, symbols):
    """HPCM_Base.decompress_hpcm with the modules decompress passes and the fusion-overlap order:
    indexes to host (synchronizes the current stream only), launch attn_s*, then CPU rANS."""
    y_spatial_prior_adaptor_list_s1, y_spatial_prior_s1 = model.y_spatial_prior_adaptor_list_s1, model.y_spatial_prior_s1_s2
    y_spatial_prior_adaptor_list_s2, y_spatial_prior_s2 = model.y_spatial_prior_adaptor_list_s2, model.y_spatial_prior_s1_s2
    y_spatial_prior_adaptor_list_s3, y_spatial_prior_s3 = model.y_spatial_prior_adaptor_list_s3, model.y_spatial_prior_s3
    adaptive_params_list, context_net = model.adaptive_params_list, model.context_net

    scales, means = common_params.chunk(2, 1)
    dtype = means.dtype
    device = means.device
    B, C, H, W = means.size()

    ############### 2-step resolution-1 (s1) (4× downsample) coding
    mask_list_s2 = model.get_mask_for_s2(B, C, H, W, dtype, device)
    mask_list_rec_s2 = model.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)

    scales_all, means_all = common_params.chunk(2, 1)
    scales_s2 = model.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
    scales_s1 = model.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
    means_s2 = model.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
    means_s1 = model.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
    common_params_s1 = torch.cat((scales_s1, means_s1), dim=1)
    context_next = common_params_s1

    mask_list = model.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)

    for i in range(2):
        if i == 0:
            scales_r = model.combine_for_writing_s1(scales_s1 * mask_list[i])
            indexes_r = model.build_indexes_conditional(scales_r)
            y_q_r = symbols(indexes_r.int().cpu(), 'hyper')  # the first host copy waits for h_s
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(2)], dim=1) + means_s1) * mask_list[i]
            y_hat_so_far = y_hat_curr_step
        else:
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s1(y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
            scales, means = context.chunk(2, 1)
            scales_r = model.combine_for_writing_s1(scales * mask_list[i])
            indexes_r = model.build_indexes_conditional(scales_r)
            host = indexes_r.int().cpu()
            context_next = model.attn_s1(context, context_next)
            y_q_r = symbols(host, 'prior')
            y_hat_curr_step = (torch.cat([y_q_r for _ in range(2)], dim=1) + means) * mask_list[i]
            y_hat_so_far = y_hat_so_far + y_hat_curr_step

    y_hat_so_far = model.recon_for_s2_s3(y_hat_so_far, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

    context_next_scales, context_next_means = context_next.chunk(2, 1)
    context_next_scales = model.recon_for_s2_s3(context_next_scales, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
    context_next_means = model.recon_for_s2_s3(context_next_means, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
    context = torch.cat((context_next_scales, context_next_means), dim=1)

    ############### 4-step resolution-2 (s2) (2× downsample) coding
    mask_list_s1 = model.get_mask_for_s1(B, C, H, W, dtype, device)
    scales_s2 = model.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
    means_s2 = model.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
    common_params_s2 = torch.cat((scales_s2, means_s2), dim=1)
    context += common_params_s2
    context_next = context_net[0](context)

    mask_list = model.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]

    for i in range(3):
        params = torch.cat((context_next, y_hat_so_far), dim=1)
        context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params), adaptive_params_list[i + 1])
        scales, means = context.chunk(2, 1)
        scales_r = model.combine_for_writing_s2(scales * mask_list[i])
        indexes_r = model.build_indexes_conditional(scales_r)
        host = indexes_r.int().cpu()
        context_next = model.attn_s2(context, context_next)
        y_q_r = symbols(host, 'prior')
        y_hat_curr_step = (torch.cat([y_q_r for _ in range(4)], dim=1) + means) * mask_list[i]
        y_hat_so_far = y_hat_so_far + y_hat_curr_step

    y_hat_so_far = model.recon_for_s2_s3(y_hat_so_far, mask_list_s2, B, C, H, W, dtype, device)

    context_next_scales, context_next_means = context_next.chunk(2, 1)
    context_next_scales = model.recon_for_s2_s3(context_next_scales, mask_list_s2, B, C, H, W, dtype, device)
    context_next_means = model.recon_for_s2_s3(context_next_means, mask_list_s2, B, C, H, W, dtype, device)
    context = torch.cat((context_next_scales, context_next_means), dim=1)

    ############### 8-step resolution-3 (s3) coding
    scales_s3 = model.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
    means_s3 = model.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
    common_params_s3 = torch.cat((scales_s3, means_s3), dim=1)
    context += common_params_s3
    context_next = context_net[1](context)

    mask_list = model.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]

    for i in range(6):
        params = torch.cat((context_next, y_hat_so_far), dim=1)
        context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params), adaptive_params_list[i + 4])
        scales, means = context.chunk(2, 1)
        scales_r = model.combine_for_writing_s3(scales * mask_list[i])
        indexes_r = model.build_indexes_conditional(scales_r)
        host = indexes_r.int().cpu()
        context_next = model.attn_s3(context, context_next)
        y_q_r = symbols(host, 'prior')
        y_hat_curr_step = (torch.cat([y_q_r for _ in range(8)], dim=1) + means) * mask_list[i]
        y_hat_so_far = y_hat_so_far + y_hat_curr_step

    y_hat = y_hat_so_far

    return y_hat
