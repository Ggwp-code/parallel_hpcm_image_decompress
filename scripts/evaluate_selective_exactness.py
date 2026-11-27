"""Timed evaluation: exact entropy decoding with optimized terminal synthesis.

For each registry checkpoint and every photograph of a full manifest: real encode,
saved file, reread, exact audit of all native controls, entropy audit of each
synthesis variant, then same-session rotating timings with raw samples.
One process per output directory; repeat in fresh processes before any claim.
HPCM family only. Rate is the complete file; PSNR is float RGB before PNG rounding.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence
from hpcm_research.session import REGISTRY, ResearchHpcmSession

EXACT = ('upstream', 'native-serial', 'native-overlap')
SYNTHESIS = ('tf32', 'fp16')
WARMUPS, SAMPLES = 10, 5
MANIFESTS = {'kodak': 'docs/kodak-manifest.json', 'clic': 'docs/clic2020-native-manifest.json',
             'tecnick': 'data/tecnick-research/manifest.json'}
COMPARISONS = [('native-serial', 'upstream'), ('native-overlap', 'upstream'), ('native-overlap', 'native-serial'),
               ('tf32', 'native-overlap'), ('fp16', 'native-overlap'), ('fp16', 'tf32')]


def measure(cases, validate):
    """10 warmups per case, then one order cycle: every case takes every position once."""
    for name, call in cases.items():
        for _ in range(WARMUPS):
            validate(name, call())
    names = list(cases)
    samples = {name: [] for name in names}
    rounds = []
    for offset in range(len(names)):
        order = names[offset:] + names[:offset]
        for name in order:
            for _ in range(SAMPLES):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = cases[name]()
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
                validate(name, result)  # outside the timer
        rounds.append(order)
    return {'orders': rounds, 'samples_ms': samples}


def psnr(original, image):
    return -10 * math.log10((original.double() - image.clamp(0, 1).double()).square().mean().item())


def reduction(rows, candidate, control):
    ratios = [row['median_ms'][candidate] / row['median_ms'][control] for row in rows]
    return {'latency_reduction': 1 - statistics.geometric_mean(ratios),
            'images_regressed': sum(ratio > 1 for ratio in ratios)}


def evaluate(checkpoint_id, items, output):
    (output / 'files').mkdir(parents=True)
    session = ResearchHpcmSession(checkpoint_id)
    rows = []
    with torch.inference_mode():
        for number, item in enumerate(items):
            path = ROOT / item['path']
            if sha256_file(path) != item['sha256']:
                raise RuntimeError(f'Photograph hash differs from manifest: {path}')
            with Image.open(path) as source:
                original = torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
            if list(original.shape[-2:]) != item['hw']:
                raise RuntimeError('Native image dimensions differ')
            saved = output / 'files' / f'{number:03d}.hpcm'
            session.encode_file(path, saved)
            blob = saved.read_bytes()
            reference = session.decode(blob, backend='upstream', audit=True)
            audited = {}
            for name in EXACT[1:]:
                assert_evidence(reference.evidence, session.decode(blob, backend=name, audit=True).evidence)
            for name in EXACT:
                audited[name] = reference.image
            for name in SYNTHESIS:
                candidate = session.decode(blob, audit=True, synthesis=name)
                for left, right in zip(reference.evidence['steps'], candidate.evidence['steps'], strict=True):
                    if not all(torch.equal(a, b) for a, b in zip(left, right, strict=True)):
                        raise AssertionError(f'Residual symbols or table indices changed: {name}')
                if not torch.equal(reference.evidence['latents'], candidate.evidence['latents']):
                    raise AssertionError(f'Synthesis input latent changed: {name}')
                if not torch.isfinite(candidate.image).all():
                    raise AssertionError(f'Nonfinite output: {name}')
                audited[name] = candidate.image

            def validate(name, value):
                if not torch.equal(value, audited[name]):
                    raise AssertionError(f'Timed decode changed reconstruction: {name}')

            cases = {name: (lambda name=name: session.decode(blob, backend=name).image) for name in EXACT}
            cases.update({name: (lambda name=name: session.decode(blob, synthesis=name).image) for name in SYNTHESIS})
            timing = measure(cases, validate)
            base = psnr(original, reference.image)
            row = {'image': item['path'], 'split': item.get('split'), 'hw': item['hw'],
                   'file': str(saved.relative_to(output)), 'file_sha256': sha256_file(saved),
                   'bpp': 8 * len(blob) / (original.shape[-2] * original.shape[-1]),
                   'exact_symbols_indices_latents': True, 'psnr_db': base,
                   'psnr_delta_db': {name: psnr(original, audited[name]) - base for name in SYNTHESIS},
                   'max_abs_pixel_delta': {name: (audited[name] - reference.image).abs().max().item() for name in SYNTHESIS},
                   'median_ms': {name: statistics.median(values) for name, values in timing['samples_ms'].items()},
                   **timing}
            rows.append(row)
            (output / f'photo-{number:03d}.json').write_text(json.dumps(row, indent=2) + '\n')
            print(checkpoint_id, path.name, {k: round(v, 1) for k, v in row['median_ms'].items()}, flush=True)
    if sha256_file(session.paths.checkpoint) != session.checkpoint_sha256:
        raise RuntimeError('Checkpoint changed during evaluation')
    splits = {'all': rows}
    for split in sorted({row['split'] for row in rows} - {None}):
        splits[split] = [row for row in rows if row['split'] == split]
    summary = {'checkpoint': checkpoint_id, 'checkpoint_sha256': session.checkpoint_sha256,
               'architecture': session.entry['architecture'], 'metric': session.entry['metric'], 'lambda': session.entry['lambda'],
               'splits': {split: {'images': len(part), 'mean_bpp': statistics.mean(row['bpp'] for row in part),
                                  'mean_psnr_db': statistics.mean(row['psnr_db'] for row in part),
                                  'mean_psnr_delta_db': {name: statistics.mean(row['psnr_delta_db'][name] for row in part) for name in SYNTHESIS},
                                  'worst_psnr_delta_db': {name: min(row['psnr_delta_db'][name] for row in part) for name in SYNTHESIS},
                                  'comparisons': {f'{a} vs {b}': reduction(part, a, b) for a, b in COMPARISONS}}
                          for split, part in splits.items()}}
    del session
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=sorted(MANIFESTS), required=True)
    parser.add_argument('--checkpoints', nargs='+', required=True, help='registry ids, evaluated in the given order')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest_path = ROOT / MANIFESTS[args.dataset]
    items = json.loads(manifest_path.read_text())['images']  # always the full manifest
    sources = [Path(__file__), *sorted((ROOT / 'hpcm_research').glob('*.py')), *sorted((ROOT / 'hpcm_codec').glob('*.py')),
               *sorted((ROOT / 'hpcm_bench').glob('*.py')), REGISTRY, manifest_path]
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in sources}
    git = lambda *command: subprocess.check_output(['git', '-C', str(ROOT), *command], text=True).strip()
    metadata = {'scope': f'one process; full {args.dataset} manifest ({len(items)} images); HPCM family; not a repeated result by itself',
                'dataset': args.dataset, 'checkpoints': args.checkpoints, 'source_sha256': hashes,
                'source_revision': git('rev-parse', 'HEAD'), 'uncommitted_changes': git('status', '--porcelain').splitlines(),
                'started': session_state(),
                'timing': {'variants': [*EXACT, *SYNTHESIS], 'warmups_per_variant': WARMUPS, 'rounds': len(EXACT) + len(SYNTHESIS),
                           'samples_per_round': SAMPLES, 'order': 'rotating', 'timer': 'perf_counter_ns, CUDA synchronized before and after',
                           'scope': 'complete decode of the saved file including container parsing; file I/O, encoding and audits excluded'}}
    summaries = []
    for checkpoint_id in args.checkpoints:
        summaries.append(evaluate(checkpoint_id, items, output / checkpoint_id))
        if 'identity' not in metadata:
            metadata['identity'] = comparison_identity(torch)
        elif comparison_identity(torch) != metadata['identity']:
            raise RuntimeError('Measurement identity changed between checkpoints')
        (output / 'partial.json').write_text(json.dumps({**metadata, 'summaries': summaries}, indent=2) + '\n')
    verify_working()
    if any(sha256_file(ROOT / name) != value for name, value in hashes.items()):
        raise RuntimeError('Source, registry or manifest changed during evaluation')
    report = {**metadata, 'summaries': summaries, 'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'partial.json').unlink()
    for summary in summaries:
        part = summary['splits']['all']
        print(summary['checkpoint'], round(part['mean_bpp'], 4), 'bpp', round(part['mean_psnr_db'], 3), 'dB',
              {name: round(100 * value['latency_reduction'], 2) for name, value in part['comparisons'].items()}, flush=True)


if __name__ == '__main__':
    main()
