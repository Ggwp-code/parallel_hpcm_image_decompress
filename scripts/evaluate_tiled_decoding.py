"""Tile-parallel decoding: latency (lambda 0.0067) and rate/quality cost (all six Base MSE rates).

Full CLIC/Tecnick manifests at native resolution, never resized (--limit is development-only and recorded).
Per photo: real encode, saved files, reread, exact audit of every tiled variant against per-tile native-overlap
session decodes, then same-session rotating timings with raw samples. Rate is the complete file; PSNR is float RGB.
Out-of-memory (or any error) on a photo/variant becomes a failure record and marks the set incomplete.
One process per output directory; repeat in fresh processes before any claim.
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
from hpcm_parallel.analysis import bd_rate
from hpcm_parallel.scheduler import ParallelDecoder
from hpcm_parallel.tiles import decode_tiled, encode_tiled, unpack_tiled
from hpcm_research.session import REGISTRY, ResearchHpcmSession

RATES = ['0.0018', '0.0035', '0.0067', '0.013', '0.025', '0.0483']
TIMING_RATE = '0.0067'
TILES = (512, 256)
WORKERS = (1, 2, 4)
WARMUPS, SAMPLES = 1, 5  # user decision 2026-11-27 (was 3 and 10) to fit the campaign into about 11 GPU-hours
MANIFESTS = {'clic': 'docs/clic2020-native-manifest.json', 'tecnick': 'data/tecnick-research/manifest.json'}


def psnr(original, image):
    return -10 * math.log10((original.double() - image.clamp(0, 1).double()).square().mean().item())


def load(path):
    with Image.open(path) as source:
        return torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255


def timed(call):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = call()
    torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6, torch.cuda.max_memory_allocated()


def failure_kind(error):
    """Worker and lock-step errors come back as RuntimeError text that names the CUDA OOM."""
    oom = isinstance(error, torch.cuda.OutOfMemoryError) or 'OutOfMemoryError' in str(error)
    return 'out_of_memory' if oom else type(error).__name__


def measure(cases, validate, failures):
    """Warmups per case, then SAMPLES rounds; the starting variant rotates every round.
    A variant that fails is recorded and left out of later rounds; the others continue."""
    alive = list(cases)

    def drop(name, phase, round_, error):
        failures.append({'variant': name, 'phase': phase, 'round': round_, 'kind': failure_kind(error), 'error': str(error)[:300]})
        alive.remove(name)
        torch.cuda.empty_cache()

    for name in list(alive):
        for w in range(WARMUPS):
            try:
                validate(name, cases[name]())
            except Exception as error:
                drop(name, 'warmup', w, error)
                break
    samples = {name: [] for name in alive}
    peaks = {name: 0 for name in alive}
    orders = []
    for r in range(SAMPLES):
        shift = r % max(len(alive), 1)
        order = alive[shift:] + alive[:shift]
        for name in order:
            try:
                torch.cuda.reset_peak_memory_stats()  # peak of this timed call only (includes resident model memory)
                result, ms, peak = timed(cases[name])
                validate(name, result)  # outside the timer
            except Exception as error:
                drop(name, 'sample', r, error)
                continue
            samples[name].append(ms)
            peaks[name] = max(peaks[name], peak)
        orders.append(order)
    return {'orders': orders, 'samples_ms': {n: v for n, v in samples.items() if n in alive},
            'median_ms': {n: statistics.median(samples[n]) for n in alive}, 'peak_gpu_bytes': {n: peaks[n] for n in alive}}


def audit_reference(session, decoders, blob, hw):
    """Serial tiled decoding must equal per-tile native-overlap decodes, and stitch to the photo's shape."""
    parsed = unpack_tiled(blob, session.checkpoint_sha256)
    references = [session.decode(t, audit=True) for t in parsed['tiles']]
    serial = decode_tiled(decoders[1], blob, audit=True)
    for ref, got in zip(references, serial['tiles'], strict=True):
        assert_evidence(ref.evidence, got['evidence'])
    if list(serial['image'].shape[-2:]) != list(hw):
        raise AssertionError(f'Stitched image shape {list(serial["image"].shape[-2:])} differs from the photo {list(hw)}')
    return references, serial['image']


def audit_variant(decoders, blob, references, serial_image, workers, lockstep):
    got = decode_tiled(decoders[workers], blob, lockstep=lockstep, audit=True)
    for ref, tile in zip(references, got['tiles'], strict=True):
        assert_evidence(ref.evidence, tile['evidence'])
    if not torch.equal(got['image'], serial_image):
        raise AssertionError('Tiled reconstruction differs from serial tiled')
    return True


def evaluate_photo(session, decoders, item, source, out, timing):
    path = ROOT / item['path']
    if sha256_file(path) != item['sha256']:
        raise RuntimeError(f'Photograph hash differs from manifest: {path}')
    original = load(path)
    if list(original.shape[-2:]) != item['hw']:
        raise RuntimeError('Native image dimensions differ')
    pixels = original.shape[-2] * original.shape[-1]
    stem = Path(item['path']).stem
    record = {'image': item['path'], 'split': item.get('split'), 'hw': item['hw'], 'rd': {}, 'failures': []}
    torch.cuda.reset_peak_memory_stats()

    def attempt(label, fn):
        try:
            return fn()
        except Exception as error:  # recorded, never skipped silently
            record['failures'].append({'variant': label, 'kind': failure_kind(error), 'error': str(error)[:300]})
        torch.cuda.empty_cache()

    def whole():
        saved = out / f'{stem}.whole.hpcm'
        session.encode_file(path, saved)
        blob = saved.read_bytes()
        decoded = session.decode(blob).image
        record['rd']['whole'] = {'bytes': len(blob), 'bpp': 8 * len(blob) / pixels, 'psnr_db': psnr(original, decoded),
                                 'file_sha256': sha256_file(saved)}
        return blob, decoded

    whole_out = attempt('whole', whole)
    blobs, images = {}, {}
    for tile in TILES:
        def tiled(tile=tile):
            saved = out / f'{stem}.t{tile}.hpcmt'
            saved.write_bytes(encode_tiled(session, original, tile))
            blob = saved.read_bytes()  # reread the saved file
            if timing:  # exactness audit at the timing rate only
                return blob, None
            return blob, decode_tiled(decoders[1], blob)['image']
        got = attempt(f'encode-t{tile}', tiled)
        if got:
            blobs[tile] = got[0]
            images[tile] = got[1]
            record['rd'][f'tiled-{tile}'] = {'bytes': len(got[0]), 'bpp': 8 * len(got[0]) / pixels,
                                             'tiles': len(unpack_tiled(got[0], None)['tiles']),
                                             'file_sha256': sha256_file(out / f'{stem}.t{tile}.hpcmt')}
            if got[1] is not None:
                attempt(f'psnr-t{tile}', lambda tile=tile, image=got[1]: record['rd'][f'tiled-{tile}'].update(psnr_db=psnr(original, image)))
    if timing and whole_out:
        audited, cases = {'whole': whole_out[1]}, {'whole': lambda: session.decode(whole_out[0]).image}
        for tile, blob in blobs.items():
            reference = attempt(f'tiled-1-t{tile}', lambda blob=blob: audit_reference(session, decoders, blob, item['hw']))
            if not reference:
                continue  # without the serial tiled reference this tile size has no audited variant
            references, image = reference
            attempt(f'psnr-t{tile}', lambda tile=tile, image=image: record['rd'][f'tiled-{tile}'].update(psnr_db=psnr(original, image)))
            variants = {'tiled-1': (1, 0), 'tiled-2': (2, 0), 'tiled-4': (4, 0), 'lockstep-4': (4, 4)}
            for name, (workers, lockstep) in variants.items():
                key = f'{name}-t{tile}'
                if name != 'tiled-1' and not attempt(key, lambda w=workers, l=lockstep: audit_variant(decoders, blob, references, image, w, l)):
                    continue  # only this variant is dropped
                audited[key] = image
                cases[key] = lambda b=blob, w=workers, l=lockstep: decode_tiled(decoders[w], b, lockstep=l)['image']

        def validate(name, value):
            expected = audited[name]
            if name.startswith('whole'):
                if not torch.equal(value, expected):
                    raise AssertionError('Timed whole decode changed')
            elif not torch.equal(value, expected):
                raise AssertionError(f'Timed tiled decode changed reconstruction: {name}')
        reference = references = None  # audit evidence must not stay allocated during timing
        before = torch.cuda.max_memory_allocated()  # encoding and audits, before the per-call resets
        measured_failures = []
        record['timing'] = measure(cases, validate, measured_failures)
        record['failures'].extend(measured_failures)
        record['peak_gpu_bytes_photo_all_phases'] = max([before, *record['timing']['peak_gpu_bytes'].values()])
    else:
        record['peak_gpu_bytes_photo_all_phases'] = torch.cuda.max_memory_allocated()
    return record


def summarize(rows, timing_only):
    rd = {}
    for variant in [f'tiled-{t}' for t in TILES]:
        if timing_only:
            rd[variant] = {'table': [], 'bd_rate': {'undefined': 'timing-only run'}}
            continue
        # mean-per-rate curves over photos complete at every rate for both whole and this variant
        complete = [i for i in range(len(rows[RATES[0]]))
                    if all('whole' in rows[r][i]['rd'] and 'psnr_db' in rows[r][i]['rd'].get(variant, {}) for r in RATES)]
        table = [{'rate': r, 'photos': len(complete),
                  'whole': {'bpp': statistics.mean(rows[r][i]['rd']['whole']['bpp'] for i in complete),
                            'psnr_db': statistics.mean(rows[r][i]['rd']['whole']['psnr_db'] for i in complete)},
                  variant: {'bpp': statistics.mean(rows[r][i]['rd'][variant]['bpp'] for i in complete),
                            'psnr_db': statistics.mean(rows[r][i]['rd'][variant]['psnr_db'] for i in complete)}}
                 for r in RATES] if complete else []
        rd[variant] = {'table': table, 'bd_rate': bd_rate([(t['whole']['bpp'], t['whole']['psnr_db']) for t in table],
                                                           [(t[variant]['bpp'], t[variant]['psnr_db']) for t in table])
                       if table else {'undefined': 'no photo complete at every rate'}}
    return rd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=sorted(MANIFESTS), required=True)
    parser.add_argument('--limit', type=int, help='development only: first N photos; recorded in the report')
    parser.add_argument('--timing-only', action='store_true', help='only the 0.0067 checkpoint: encode, audit, timing and its RD point; no BD-rate')
    args = parser.parse_args()
    rates = [TIMING_RATE] if args.timing_only else [TIMING_RATE, *(r for r in RATES if r != TIMING_RATE)]  # timing rate first
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest_path = ROOT / MANIFESTS[args.dataset]
    items = json.loads(manifest_path.read_text())['images']
    if args.limit:
        items = items[:args.limit]
    for item in items:  # before any encode: every selected photo must match the manifest
        with Image.open(ROOT / item['path']) as source:
            height, width = source.height, source.width
        if sha256_file(ROOT / item['path']) != item['sha256'] or [height, width] != item['hw']:
            raise RuntimeError(f"Photograph differs from manifest: {item['path']}")
    sources = [Path(__file__), *(p for d in ('hpcm_parallel', 'hpcm_research', 'hpcm_codec', 'hpcm_bench') for p in sorted((ROOT / d).glob('*.py'))),
               REGISTRY, manifest_path]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}
    git = lambda *c: subprocess.check_output(['git', '-C', str(ROOT), *c], text=True).strip()
    metadata = {'scope': f'one process; {args.dataset} manifest, {len(items)} of its images, native resolution; HPCM Base MSE; not a repeated result by itself',
                'dataset': args.dataset, 'limit': args.limit, 'timing_only': args.timing_only, 'rates_run': rates, 'development_limited': bool(args.limit),
                'tile_sizes': TILES, 'rates': RATES, 'source_sha256': hashes, 'source_revision': git('rev-parse', 'HEAD'),
                'uncommitted_changes': git('status', '--porcelain').splitlines(), 'started': session_state(),
                'timing': {'checkpoint': f'hpcm-base-mse-{TIMING_RATE}', 'protocol_change': 'user decision 2026-11-27: 1 warm-up and 5 samples per variant per photo (was 3 and 10) to fit the campaign into about 11 GPU-hours', 'warmups_per_variant': WARMUPS, 'samples_per_variant': SAMPLES,
                           'order': 'rotating each round', 'timer': 'perf_counter_ns, CUDA synchronized before and after',
                           'variants': ['whole', *(f'tiled-{w}' for w in WORKERS), 'lockstep-4 (only if audited exact)'],
                           'scope': 'complete decode of the saved file; encoding and audits excluded'}}
    rows, checkpoints = {}, {}
    with torch.inference_mode():
        for rate in rates:
            session = ResearchHpcmSession(f'hpcm-base-mse-{rate}')
            checkpoints[rate] = session.checkpoint_sha256
            decoders = {w: ParallelDecoder(session, w) for w in WORKERS}
            out = output / 'files' / rate
            out.mkdir(parents=True)
            rows[rate] = []
            for item in items:
                row = evaluate_photo(session, decoders, item, None, out, rate == TIMING_RATE)
                rows[rate].append(row)
                with (output / 'photos.jsonl').open('a') as lines:  # crash safety: one flushed line per finished photo
                    lines.write(json.dumps({'rate': rate, **row}) + '\n')
                    lines.flush()
                print(rate, Path(item['path']).name, {k: round(v['bpp'], 3) for k, v in row['rd'].items()},
                      {k: round(v, 1) for k, v in (row.get('timing') or {}).get('median_ms', {}).items()},
                      [f['variant'] for f in row['failures']], flush=True)
            if sha256_file(session.paths.checkpoint) != session.checkpoint_sha256:
                raise RuntimeError('Checkpoint changed during evaluation')
            for d in decoders.values():
                getattr(d, 'close', lambda: None)()
            del d  # the loop variable would keep the last decoder and its session alive
            del session, decoders
            torch.cuda.empty_cache()
            if 'identity' not in metadata:
                metadata['identity'] = comparison_identity(torch)
            elif comparison_identity(torch) != metadata['identity']:
                raise RuntimeError('Measurement identity changed between checkpoints')
    verify_working()
    if any(sha256_file(ROOT / n) != v for n, v in hashes.items()):
        raise RuntimeError('Source, registry or manifest changed during evaluation')
    failures = [{'rate': r, 'image': row['image'], **f} for r in rates for row in rows[r] for f in row['failures']]
    timing_rows = rows[TIMING_RATE]
    latency = {}
    for t in TILES:
        for variant in ('tiled-1', 'tiled-2', 'tiled-4', 'lockstep-4'):
            usable = [row for row in timing_rows if row.get('timing') and 'whole' in row['timing']['median_ms']
                      and f'{variant}-t{t}' in row['timing']['median_ms']]
            ratios = [row['timing']['median_ms'][f'{variant}-t{t}'] / row['timing']['median_ms']['whole'] for row in usable]
            if ratios:
                latency[f'{variant}-t{t}'] = {'photos': len(ratios), 'geomean_ratio_vs_whole': statistics.geometric_mean(ratios),
                                              'median_ms_per_photo': [row['timing']['median_ms'][f'{variant}-t{t}'] for row in usable]}
    report = {**metadata, 'checkpoint_sha256': checkpoints, 'complete': not failures,
              'note': 'INCOMPLETE: failure records present; photos were never resized' if failures else 'all photos and variants completed',
              'latency': latency, 'rd': summarize(rows, args.timing_only), 'failures': failures,
              'peak_gpu_bytes_photo_all_phases_max': max(row['peak_gpu_bytes_photo_all_phases'] for r in rates for row in rows[r]),
              'photos': rows, 'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'complete': report['complete'], 'latency': {k: v['geomean_ratio_vs_whole'] for k, v in latency.items()},
                      'bd_rate': {k: v['bd_rate'] for k, v in report['rd'].items()}}, indent=2), flush=True)
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
