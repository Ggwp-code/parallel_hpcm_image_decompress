"""Development-only selective-exactness spike; does not change the public codec.

Use a new output directory per process. Times include FP32/FP16 boundary casts.
This is an experimental harness, not a supported reduced-precision decoder.
"""

import argparse
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import audit_roundtrip, crop_image, pad_image
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence, verify_checkpoint
from hpcm_codec import CodecSession


class HalfSynthesis(torch.nn.Module):
    def __init__(self, exact):
        super().__init__()
        self.synthesis = copy.deepcopy(exact).half()

    def forward(self, latents):
        # The caller's entropy-critical FP32 latent remains untouched.
        return self.synthesis(latents.to(torch.float16)).float()


@contextmanager
def synthesis_module(model, module):
    previous = model.g_s
    model.g_s = module
    try:
        yield
    finally:
        model.g_s = previous


def assert_entropy_equal(expected, actual):
    if len(expected['steps']) != 12 or len(actual['steps']) != 12:
        raise AssertionError('Expected all 12 real entropy calls')
    for left, right in zip(expected['steps'], actual['steps']):
        for original, candidate in zip(left, right):
            if not torch.equal(original, candidate):
                raise AssertionError('Residual symbols or table indices changed')
    if not torch.equal(expected['latents'], actual['latents']):
        raise AssertionError('Entropy-critical synthesis input changed')


def psnr(original, reconstructed):
    mse = (original.double() - reconstructed.double()).square().mean().item()
    if not math.isfinite(mse) or mse <= 0:
        raise RuntimeError('Invalid photographic reconstruction MSE')
    return -10 * math.log10(mse)


def measure(cases, validate):
    samples = {name: [] for name in cases}
    rounds = []
    for name, call in cases.items():
        for _ in range(10):
            validate(name, call())
    names = list(cases)
    # Each case occupies every ordering position equally often.
    for index in range(2 * len(names)):
        offset = index % len(names)
        order = names[offset:] + names[:offset]
        values = {}
        for name in order:
            values[name] = []
            for _ in range(5):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = cases[name]()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                validate(name, result)
                samples[name].append(elapsed)
                values[name].append(elapsed)
        rounds.append({'order': order, 'samples_ms': values})
    return {'rounds': rounds, 'samples_ms': samples,
            'median_ms': {name: statistics.median(values) for name, values in samples.items()}}


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'files').mkdir()
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    session = CodecSession()
    digest = verify_checkpoint(ROOT, session.paths.checkpoint)
    manifest_path = ROOT / 'docs/kodak-manifest.json'
    manifest_digest = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())['images']
    if [item['id'] for item in manifest] != list(range(1, 25)):
        raise RuntimeError('Full fixed Kodak manifest required')
    items = [item for item in manifest if item['split'] == 'development']
    if [item['id'] for item in items] != list(range(1, 7)):
        raise RuntimeError('Only the six fixed Kodak development images may be timed')
    identity = comparison_identity(torch)
    source_paths = [Path(__file__), *sorted((ROOT / 'hpcm_bench').glob('*.py')),
                    *sorted((ROOT / 'hpcm_codec').glob('*.py')),
                    *sorted((ROOT / '.runtime/hpcm-native').glob('*.so')),
                    *sorted((ROOT / '.runtime/stage-ans').glob('*.so'))]
    source_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths}
    for path in source_paths:
        if path.suffix == '.py':
            target = output / 'source-snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    metadata = {'scope': 'throwaway six-image Kodak development synthesis FP16 spike',
                'checkpoint_sha256': digest, 'manifest_sha256': manifest_digest,
                'script_sha256': sha256_file(Path(__file__)),
                'source_and_native_sha256': source_hashes,
                'runtime_versions': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                     'cudnn': torch.backends.cudnn.version()},
                'identity': identity, 'started': session_state(),
                'timing': 'synchronized perf_counter_ns; 10 warmups; 5 samples per rotated round; 2 complete order cycles',
                'quality': 'RGB PSNR against source in [0,1], clamped float reconstruction before PNG rounding',
                'gate': 'at least 0.15 reduction in geometric-mean paired total latency versus native-overlap',
                'precision': 'deep-copied g_s weights and activations FP16; input cast and FP32 output cast included; entropy path unchanged'}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    exact = session.model.g_s
    half = HalfSynthesis(exact).eval()
    rows = []
    with torch.inference_mode():
        for item in items:
            path = ROOT / item['path']
            if sha256_file(path) != item['sha256']:
                raise RuntimeError('Photograph hash differs from manifest')
            with Image.open(path) as source:
                array = np.array(source.convert('RGB'), copy=True)
            original = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
            if list(original.shape[-2:]) != item['hw']:
                raise RuntimeError('Native image dimensions differ')
            encoded_reference, encoder_audit = audit_roundtrip(session.model, pad_image(original))
            saved = output / 'files' / f"kodim{item['id']:02d}.hpcm"
            session.encode_file(path, saved)
            blob = saved.read_bytes()
            encoded = unpack_bitstream(blob, digest)
            if (encoded['strings'] != encoded_reference['strings']
                    or tuple(encoded['shape']) != tuple(encoded_reference['shape'])):
                raise AssertionError('Saved payload differs from audited encoder')
            reference = session.decode(blob, backend='upstream', audit=True)
            for backend in ('native-serial', 'native-overlap'):
                assert_evidence(reference.evidence, session.decode(blob, backend=backend, audit=True).evidence)
            with synthesis_module(session.model, half):
                candidate = session.decode(blob, backend='native-overlap', audit=True)
            assert_entropy_equal(reference.evidence, candidate.evidence)
            if not torch.isfinite(candidate.image).all():
                raise AssertionError('Nonfinite half-precision output')
            latents = reference.evidence['latents']
            before = latents.clone()
            exact_output = exact(latents).clamp(0, 1)
            half_raw = half(latents)
            if not torch.isfinite(half_raw).all():
                raise AssertionError('Nonfinite half synthesis before clamping')
            half_output = half_raw.clamp(0, 1)
            if not torch.equal(crop_image(exact_output, item['hw']), reference.image):
                raise AssertionError('Isolated exact synthesis differs from actual decode')
            if not torch.equal(crop_image(half_output, item['hw']), candidate.image):
                raise AssertionError('Isolated half synthesis differs from actual decode')

            def validate_synthesis(name, value):
                expected = exact_output if name == 'fp32' else half_output
                if not torch.equal(value, expected):
                    raise AssertionError('Timed synthesis changed its measured reconstruction')

            synthesis = measure({'fp32': lambda: exact(latents).clamp_(0, 1),
                                 'fp16': lambda: half(latents).clamp_(0, 1)}, validate_synthesis)
            if not torch.equal(before, latents):
                raise AssertionError('Synthesis mutated the input latent')

            def decode_half():
                with synthesis_module(session.model, half):
                    return session.decode(blob, backend='native-overlap').image

            def validate_decode(name, value):
                expected = candidate.image if name == 'selective-fp16' else reference.image
                if not torch.equal(value, expected):
                    raise AssertionError('Timed full decode changed reconstruction')

            total = measure({
                'upstream': lambda: session.decode(blob, backend='upstream').image,
                'native-serial': lambda: session.decode(blob, backend='native-serial').image,
                'native-overlap': lambda: session.decode(blob, backend='native-overlap').image,
                'selective-fp16': decode_half,
            }, validate_decode)
            baseline_psnr = psnr(original, reference.image)
            candidate_psnr = psnr(original, candidate.image)
            row = {'image': item['path'], 'split': item['split'], 'hw': item['hw'],
                   'image_sha256': item['sha256'], 'file_sha256': sha256_file(saved),
                   'file': str(saved.relative_to(output)), 'container_bytes': len(blob),
                   'encoder_audit': encoder_audit, 'entropy_calls': 12,
                   'exact_symbols_indices_latents': True,
                   'fp32_psnr_db': baseline_psnr, 'fp16_psnr_db': candidate_psnr,
                   'psnr_delta_db': candidate_psnr - baseline_psnr,
                   'max_abs_pixel_delta': (reference.image - candidate.image).abs().max().item(),
                   'reconstruction_bit_exact': torch.equal(reference.image, candidate.image),
                   'synthesis': synthesis, 'total_decode': total,
                   'isolated_saved_fraction_of_total': (synthesis['median_ms']['fp32'] - synthesis['median_ms']['fp16']) / total['median_ms']['native-overlap'],
                   'measured_total_reduction': 1 - total['median_ms']['selective-fp16'] / total['median_ms']['native-overlap']}
            rows.append(row)
            (output / f"photo-{item['id']:02d}.json").write_text(json.dumps(row, indent=2) + '\n')
            print(f"{path.name}: synthesis {synthesis['median_ms']}; total saving {row['measured_total_reduction']:.2%}; PSNR delta {row['psnr_delta_db']:+.6f} dB", flush=True)
    verify_working()
    if verify_checkpoint(ROOT, session.paths.checkpoint) != digest or comparison_identity(torch) != identity:
        raise RuntimeError('Checkpoint or measurement identity changed')
    if sha256_file(manifest_path) != manifest_digest or sha256_file(Path(__file__)) != metadata['script_sha256']:
        raise RuntimeError('Manifest or script changed')
    if any(sha256_file(ROOT / name) != value for name, value in source_hashes.items()):
        raise RuntimeError('Experimental implementation or native binary changed')
    reduction = 1 - statistics.geometric_mean(1 - row['measured_total_reduction'] for row in rows)
    summary = {'images': len(rows), 'measured_total_reduction': reduction,
               'mean_psnr_delta_db': statistics.mean(row['psnr_delta_db'] for row in rows),
               'worst_psnr_delta_db': min(row['psnr_delta_db'] for row in rows),
               'passes_latency_gate': reduction >= 0.15,
               'decision_scope': 'single development process; no reporting or cross-device claim'}
    report = {**metadata, 'images': rows, 'summary': summary,
              'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
