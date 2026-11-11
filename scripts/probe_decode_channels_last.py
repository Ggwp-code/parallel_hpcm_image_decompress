"""Development-only control: complete decode with a tuned FP32 synthesis layout.

Asks whether FP16 terminal synthesis still clears the 15% gate when the FP32
control uses channels-last. Six Kodak development photographs, real encode,
saved file, reread, exact entropy audit for every variant. Not a supported
backend. Use a new output path per process.
"""

import argparse
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image
import torch

from probe_synthesis_fp16 import ROOT, HalfSynthesis, assert_entropy_equal, measure, psnr, synthesis_module
from probe_synthesis_tuned_fp32 import Tuned

from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence, verify_checkpoint
from hpcm_codec import CodecSession

EXACT = ('upstream', 'native-serial', 'native-overlap')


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
    scripts = [Path(__file__), Path(__file__).with_name('probe_synthesis_fp16.py'),
               Path(__file__).with_name('probe_synthesis_tuned_fp32.py')]
    metadata = {'scope': 'six-image Kodak development complete-decode control; not reporting evidence',
                'checkpoint_sha256': digest, 'identity': identity, 'started': session_state(),
                'script_sha256': {path.name: sha256_file(path) for path in scripts},
                'timing': 'synchronized perf_counter_ns; 10 warmups; 5 samples per rotated round; 12 rounds; casts and layout conversion inside timers'}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    exact = session.model.g_s
    modules = {'selective-fp32-channels-last': Tuned(exact, torch.float32, False).eval(),
               'selective-fp16': HalfSynthesis(exact).eval(),
               'selective-fp16-channels-last': Tuned(exact, torch.float16, False).eval()}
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
            for backend in EXACT[1:]:
                assert_evidence(reference.evidence, session.decode(blob, backend=backend, audit=True).evidence)
            audited = {name: reference.image for name in EXACT}
            for name, module in modules.items():
                with synthesis_module(session.model, module):
                    candidate = session.decode(blob, backend='native-overlap', audit=True)
                assert_entropy_equal(reference.evidence, candidate.evidence)
                if not torch.isfinite(candidate.image).all():
                    raise AssertionError(f'Nonfinite output: {name}')
                audited[name] = candidate.image

            def decode(name):
                if name in EXACT:
                    return session.decode(blob, backend=name).image
                with synthesis_module(session.model, modules[name]):
                    return session.decode(blob, backend='native-overlap').image

            def validate(name, value):
                if not torch.equal(value, audited[name]):
                    raise AssertionError(f'Timed decode changed reconstruction: {name}')

            total = measure({name: (lambda name=name: decode(name)) for name in audited}, validate)
            base = psnr(original, reference.image)
            row = {'image': item['path'], 'hw': item['hw'], 'file_sha256': sha256_file(saved),
                   'exact_symbols_indices_latents': True, 'total_decode': total, 'fp32_psnr_db': base,
                   'psnr_delta_db': {name: psnr(original, audited[name]) - base for name in modules},
                   'max_abs_pixel_delta': {name: (audited[name] - reference.image).abs().max().item() for name in modules}}
            rows.append(row)
            (output / f"photo-{item['id']:02d}.json").write_text(json.dumps(row, indent=2) + '\n')
            print(path.name, {k: round(v, 2) for k, v in total['median_ms'].items()}, flush=True)
    verify_working()
    if verify_checkpoint(ROOT, session.paths.checkpoint) != digest or comparison_identity(torch) != identity:
        raise RuntimeError('Checkpoint or measurement identity changed')
    if any(sha256_file(path) != metadata['script_sha256'][path.name] for path in scripts):
        raise RuntimeError('Experiment source changed during the run')

    def reduction(candidate, control):
        return 1 - statistics.geometric_mean(row['total_decode']['median_ms'][candidate] / row['total_decode']['median_ms'][control] for row in rows)

    summary = {'reduction_vs_native_overlap': {name: reduction(name, 'native-overlap') for name in modules},
               'fp16_channels_last_vs_fp32_channels_last': reduction('selective-fp16-channels-last', 'selective-fp32-channels-last'),
               'fp16_vs_fp32_channels_last': reduction('selective-fp16', 'selective-fp32-channels-last')}
    report = {**metadata, 'images': rows, 'summary': summary, 'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
