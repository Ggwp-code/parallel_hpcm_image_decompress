"""Run the unchanged HPCM real-bitstream decoder and audit its dependencies."""

import argparse
from contextlib import contextmanager
import importlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import time

from .protocol import native_provenance, sha256_file, summarize_ms, verify_upstream


def pad_image(image):
    import torch.nn.functional as functional
    height, width = image.shape[-2:]
    dh, dw = -height % 256, -width % 256
    return functional.pad(image, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))


def crop_image(image, size):
    height, width = size
    top = (image.shape[-2] - height) // 2
    left = (image.shape[-1] - width) // 2
    return image[..., top:top + height, left:left + width]


def load_model(upstream: Path, checkpoint: Path, native: Path):
    import torch
    verify_upstream(upstream)
    if not torch.cuda.is_available():
        raise RuntimeError('HPCM requires CUDA; this session may need GPU access outside the sandbox')
    # Upstream relative imports expect these two native modules in its package.
    # Build and load them outside the clean reference checkout.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(upstream.resolve()))
    for short_name in ['_CXX', 'unbounded_ans']:
        name = f'src.entropy_models.{short_name}'
        if name not in sys.modules:
            candidates = list(native.glob(f'{short_name}*.so'))
            if len(candidates) != 1:
                raise RuntimeError(f'Build exactly one {short_name} extension in {native}')
            spec = importlib.util.spec_from_file_location(name, candidates[0])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = module
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_class = importlib.import_module('src.models.HPCM_Base').HPCM
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = model_class().eval()
    model.load_state_dict(state, strict=True)
    model.update(torch.exp(torch.linspace(math.log(0.12), math.log(64), 60)))
    return model.cuda()


def assert_step(expected_symbols, actual_symbols, expected_indexes, actual_indexes):
    import torch
    if not torch.equal(expected_indexes, actual_indexes):
        raise RuntimeError('Encoder/decoder probability-table indices differ')
    if not torch.equal(expected_symbols, actual_symbols):
        raise RuntimeError('Encoder/decoder residual symbols differ')


def audit_roundtrip(model, image):
    """Check actual coded symbols/indices and reference latents outside timing."""
    import torch
    snapshots = []
    captured_latents = []
    compress_symbols = model.compress_symbols
    decompress_symbols = model.decompress_symbols
    decoded_steps = 0

    def snapshot(tensor):
        return tensor.detach().reshape(-1).cpu().clone()

    def record_encode(symbols, indexes, *args):
        snapshots.append((snapshot(symbols).int(), snapshot(indexes).int()))
        return compress_symbols(symbols, indexes, *args)

    def record_decode(indexes, *args):
        nonlocal decoded_steps
        if decoded_steps >= len(snapshots):
            raise RuntimeError('Decoder consumed more entropy steps than the encoder')
        symbols = decompress_symbols(indexes, *args)
        expected_symbols, expected_indexes = snapshots[decoded_steps]
        assert_step(expected_symbols, snapshot(symbols).int(), expected_indexes, snapshot(indexes).int())
        decoded_steps += 1
        return symbols

    hook = model.g_s.register_forward_pre_hook(lambda _module, inputs: captured_latents.append(inputs[0].detach().clone()))
    try:
        with torch.inference_mode():
            reference = model(image, training=False)['x_hat'].clamp(0, 1)
            model.compress_symbols = record_encode
            encoded = model.compress(image)
            model.decompress_symbols = record_decode
            reconstructed = model.decompress(encoded['strings'], encoded['shape'])['x_hat']
        if decoded_steps != len(snapshots) or decoded_steps != 12:
            raise RuntimeError(f'Expected 12 entropy steps; encoded {len(snapshots)}, decoded {decoded_steps}')
        if len(captured_latents) != 2 or not torch.equal(*captured_latents):
            raise RuntimeError('Reference and decoded main latents differ')
        if not torch.equal(reference, reconstructed):
            raise RuntimeError('Reference and decoded reconstruction differ')
        return encoded, {'entropy_calls': decoded_steps, 'exact_residuals_and_indices': True,
                         'exact_latents': True, 'exact_reconstruction': True}
    finally:
        hook.remove()
        # Remove instance overrides to restore the original static methods.
        model.__dict__.pop('compress_symbols', None)
        model.__dict__.pop('decompress_symbols', None)


@contextmanager
def profile_annotations(model):
    """Annotate one diagnostic decode without affecting clean measurements."""
    from torch.profiler import record_function
    handles = []
    stacks = {}
    names = ['h_s', 'g_s', 'y_spatial_prior_s1_s2', 'y_spatial_prior_s3',
             'attn_s1', 'attn_s2', 'attn_s3', 'context_net.0', 'context_net.1']
    for name in names:
        module = model.get_submodule(name)
        stack = stacks.setdefault(name, [])

        def before(_module, _inputs, label=name, contexts=stack):
            context = record_function(f'hpcm.{label}')
            context.__enter__()
            contexts.append(context)

        def after(_module, _inputs, _output, contexts=stack):
            contexts.pop().__exit__(None, None, None)

        handles.extend([module.register_forward_pre_hook(before), module.register_forward_hook(after)])
    originals = {}
    for name in ['build_indexes_conditional', 'decompress_symbols']:
        original = getattr(model, name)
        originals[name] = original

        def wrapped(*args, function=original, label=name, **kwargs):
            with record_function(f'hpcm.{label}'):
                return function(*args, **kwargs)

        setattr(model, name, wrapped)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for stack in stacks.values():
            while stack:
                stack.pop().__exit__(None, None, None)
        for name in originals:
            model.__dict__.pop(name, None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--upstream', type=Path, default=Path('third_party/lic-hpcm'))
    parser.add_argument('--native', type=Path, default=Path('.runtime/hpcm-native'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 1 or args.threads < 1:
        parser.error('warmup must be nonnegative; repeats and threads must be positive')

    import numpy as np
    from PIL import Image
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = load_model(args.upstream, args.checkpoint, args.native)
    with Image.open(args.image) as source:
        image = torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
    size = tuple(image.shape[-2:])
    padded = pad_image(image)
    encoded, audit = audit_roundtrip(model, padded)
    strings, shape = encoded['strings'], encoded['shape']

    def decode():
        return crop_image(model.decompress(strings, shape)['x_hat'], size)

    samples = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            decode()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            reconstructed = decode()
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / 1_000_000)
        peak_bytes = torch.cuda.max_memory_allocated()
    mse = (image - reconstructed).square().mean().item()
    payload_bytes = sum(map(len, strings))
    versions = {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'scipy', 'Pillow', 'einops', 'pybind11']}
    report = {
        'variant': 'upstream-hpcm-base', 'evidence': 'development-baseline' if args.warmup >= 10 and args.repeats >= 30 else 'smoke',
        'source_commit': verify_upstream(args.upstream), 'source_dirty': False,
        'checkpoint_sha256': sha256_file(args.checkpoint), 'image_sha256': sha256_file(args.image),
        'image': str(args.image), 'original_hw': size, 'padded_hw': list(padded.shape[-2:]),
        'checkpoint': str(args.checkpoint), 'model': 'HPCM_Base',
        'scale_table': {'min': 0.12, 'max': 64, 'entries': 60},
        'python': platform.python_version(), 'packages': versions, 'cuda_runtime': torch.version.cuda,
        'native': native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__)
                                     for name in ['_CXX', 'unbounded_ans']}, args.native / 'build.json'),
        'gpu': torch.cuda.get_device_name(), 'threads': args.threads, 'interop_threads': 1,
        'deterministic_cudnn': True, 'tf32': False,
        'warmup': args.warmup, 'samples_ms': samples, **summarize_ms(samples),
        'peak_allocated_gpu_bytes': peak_bytes, 'payload_bytes': payload_bytes,
        'main_payload_bytes': len(strings[0]), 'hyperprior_payload_bytes': len(strings[1]),
        'payload_bpp': payload_bytes * 8 / (size[0] * size[1]), 'container_bpp': None,
        'psnr_float_db': -10 * math.log10(mse) if mse > 0 else None,
        'correctness': audit,
        'timing_scope': 'in-memory upstream decode through final crop; synchronized; excludes load, encode, audit and profiler',
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.profile:
        from torch.profiler import ProfilerActivity, profile, record_function
        with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True) as trace:
            with profile_annotations(model), record_function('hpcm.complete_decode'):
                decode()
                torch.cuda.synchronize()
        trace.export_chrome_trace(str(args.output / 'trace.json'))
        (args.output / 'profile.txt').write_text(trace.key_averages().table(sort_by='self_cuda_time_total', row_limit=40))
        report['profile_trace'] = 'trace.json'
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.output / 'report.json'), **summarize_ms(samples), 'payload_bpp': report['payload_bpp'], 'correctness': audit}, indent=2))


if __name__ == '__main__':
    main()
