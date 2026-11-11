"""Development-only control: is the FP32 synthesis baseline in the FP16 probe untuned?

Isolated terminal synthesis on real decoded latents of the six Kodak development
photographs. Adds channels-last and cuDNN autotuning to FP32 and FP16. Not a
complete-decode measurement and not a supported backend. New output path per process.
"""

import argparse
import copy
import json
from pathlib import Path
import statistics

import torch

from probe_synthesis_fp16 import ROOT, HalfSynthesis, measure, psnr

import numpy as np
from PIL import Image

from hpcm_bench.baseline import crop_image
from hpcm_bench.measurement import comparison_identity
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence, verify_checkpoint
from hpcm_codec import CodecSession


class Tuned(torch.nn.Module):
    def __init__(self, exact, dtype, autotune):
        super().__init__()
        self.synthesis = copy.deepcopy(exact).to(dtype=dtype, memory_format=torch.channels_last)
        self.dtype, self.autotune = dtype, autotune

    def forward(self, latents):
        # Flags are scoped to this call; the exact decoder keeps its settings.
        with torch.backends.cudnn.flags(enabled=True, benchmark=self.autotune, deterministic=not self.autotune):
            return self.synthesis(latents.to(dtype=self.dtype, memory_format=torch.channels_last)).float()


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'files').mkdir()
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    session = CodecSession()
    digest = verify_checkpoint(ROOT, session.paths.checkpoint)
    manifest = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
    items = [item for item in manifest if item['split'] == 'development']
    if [item['id'] for item in items] != list(range(1, 7)):
        raise RuntimeError('Only the six fixed Kodak development images may be timed')
    identity = comparison_identity(torch)
    exact = session.model.g_s
    modules = {'fp32': exact,
               'fp32-channels-last': Tuned(exact, torch.float32, False).eval(),
               'fp32-channels-last-autotune': Tuned(exact, torch.float32, True).eval(),
               'fp16': HalfSynthesis(exact).eval(),
               'fp16-channels-last-autotune': Tuned(exact, torch.float16, True).eval()}
    rows = []
    with torch.inference_mode():
        for item in items:
            path = ROOT / item['path']
            if sha256_file(path) != item['sha256']:
                raise RuntimeError('Photograph hash differs from manifest')
            with Image.open(path) as source:
                original = torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
            saved = output / 'files' / f"kodim{item['id']:02d}.hpcm"
            session.encode_file(path, saved)
            blob = saved.read_bytes()
            reference = session.decode(blob, backend='upstream', audit=True)
            assert_evidence(reference.evidence, session.decode(blob, backend='native-overlap', audit=True).evidence)
            latents = reference.evidence['latents']
            before = latents.clone()
            outputs = {name: module(latents).clamp(0, 1) for name, module in modules.items()}
            if not torch.equal(crop_image(outputs['fp32'], item['hw']), reference.image):
                raise AssertionError('Isolated exact synthesis differs from actual decode')

            def validate(name, value):
                # Autotuned algorithms may differ between calls; bound the drift instead.
                if not torch.isfinite(value).all() or (value - outputs['fp32']).abs().max().item() > 0.01:
                    raise AssertionError(f'{name} synthesis left the measured reconstruction')

            timing = measure({name: (lambda module=module: module(latents).clamp_(0, 1))
                              for name, module in modules.items()}, validate)
            if not torch.equal(before, latents):
                raise AssertionError('Synthesis mutated the input latent')
            base = psnr(original, reference.image)
            row = {'image': item['path'], 'hw': item['hw'], 'file_sha256': sha256_file(saved),
                   'synthesis': timing, 'fp32_psnr_db': base,
                   'psnr_delta_db': {name: psnr(original, crop_image(value, item['hw'])) - base for name, value in outputs.items()},
                   'max_abs_pixel_delta': {name: (value - outputs['fp32']).abs().max().item() for name, value in outputs.items()}}
            rows.append(row)
            print(path.name, {k: round(v, 2) for k, v in timing['median_ms'].items()}, flush=True)
    verify_working()
    if verify_checkpoint(ROOT, session.paths.checkpoint) != digest or comparison_identity(torch) != identity:
        raise RuntimeError('Checkpoint or measurement identity changed')
    speedup = {name: statistics.geometric_mean(row['synthesis']['median_ms']['fp32'] / row['synthesis']['median_ms'][name] for row in rows)
               for name in modules}
    report = {'scope': 'isolated synthesis, six Kodak development images, one process; not complete decode',
              'checkpoint_sha256': digest, 'script_sha256': sha256_file(Path(__file__)), 'identity': identity,
              'timing': 'synchronized perf_counter_ns; 10 warmups; 5 samples per rotated round; 10 rounds; casts and layout conversion inside timers',
              'images': rows, 'speedup_vs_fp32_geomean': speedup}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(speedup, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
