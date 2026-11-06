"""Compare preserved HPCM and scheduling variants on real photograph files."""

import argparse
import csv
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from .baseline import audit_roundtrip, crop_image, load_model, pad_image
from .bitstream import pack_bitstream, unpack_bitstream
from .protocol import native_provenance, sha256_file, summarize_ms, verify_upstream
from .validation import assert_evidence, decode_evidence, verify_baseline, verify_checkpoint
from .variants import VARIANTS, decoder_variant

ROOT = Path(__file__).resolve().parents[1]


def relative_speedups(medians):
    if any(not math.isfinite(value) or value <= 0 for value in medians.values()):
        raise ValueError('Positive finite latencies are required for speedup ratios')
    return {'vs_upstream': {name: medians['upstream'] / value for name, value in medians.items()},
            'vs_serial_control': {name: medians['deferred-serial'] / value for name, value in medians.items()}}


def summarize_experiment(records):
    result = {}
    for split in ['development', 'reporting', 'all']:
        rows = [row for row in records if split == 'all' or row['split'] == split]
        if not rows:
            result[split] = None
            continue
        names = list(rows[0]['variants'])
        if any(not math.isfinite(item['median_ms']) or item['median_ms'] <= 0
               for row in rows for item in row['variants'].values()):
            raise ValueError('Positive finite latencies are required for speedup ratios')
        result[split] = {'images': len(rows), 'geomean_speedup_vs_upstream': {
            name: statistics.geometric_mean(row['variants']['upstream']['median_ms'] / row['variants'][name]['median_ms'] for row in rows)
            for name in names}, 'geomean_speedup_vs_serial_control': {
            name: statistics.geometric_mean(row['variants']['deferred-serial']['median_ms'] / row['variants'][name]['median_ms'] for row in rows)
            for name in names}}
    return result


def gpu_state():
    try:
        return subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version,pstate,temperature.gpu,power.draw,clocks.sm',
                                        '--format=csv,noheader'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def profile_overlap(model, encoded, original_hw, output):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    with torch.inference_mode(), decoder_variant(model, 'fusion-overlap', annotate=True):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            with record_function('hpcm.complete_decode'):
                crop_image(model.decompress(encoded['strings'], encoded['shape'])['x_hat'], original_hw)
                torch.cuda.synchronize()
    path = output / 'overlap-trace.json'
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())['traceEvents']
    cpu = [e for e in events if e.get('ph') == 'X' and e.get('name') == 'hpcm.rans_native' and e.get('cat') == 'user_annotation']
    gpu = [e for e in events if e.get('ph') == 'X' and e.get('name') == 'hpcm.fusion_compute' and e.get('cat') == 'gpu_user_annotation']
    covered = sum(max(0, min(g['ts'] + g['dur'], c['ts'] + c['dur']) - max(g['ts'], c['ts'])) for g in gpu for c in cpu)
    total = sum(g['dur'] for g in gpu)
    return {'cpu_rans_regions': len(cpu), 'gpu_fusion_regions': len(gpu),
            'gpu_fusion_span_ms': total / 1000, 'fusion_cpu_rans_intersection_ms': covered / 1000,
            'fusion_span_fraction_overlapping_native_rans': covered / total if total else None,
            'scope': 'single separate instrumented decode; annotation-span intersection, not a speedup estimate'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=['development', 'reporting', 'all'], default='all')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--per-round', type=int, default=5)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args(argv)
    if args.warmup < 10 or args.rounds < 6 or args.rounds % 3 or args.per_round < 5:
        parser.error('Use >=10 warm-ups, >=6 rounds divisible by 3, and >=5 samples per round; this is not a smoke runner')
    verify_baseline(ROOT)
    manifest_path = ROOT / 'docs/kodak-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if sorted(item['id'] for item in manifest['images']) != list(range(1, 25)):
        raise RuntimeError('The complete fixed Kodak manifest is required')
    for item in manifest['images']:
        expected_split = 'development' if item['id'] <= 6 else 'reporting'
        if item['split'] != expected_split or sha256_file(ROOT / item['path']) != item['sha256']:
            raise RuntimeError(f"Dataset identity or split changed: {item['path']}")
    items = [item for item in manifest['images'] if args.split == 'all' or item['split'] == args.split]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'files').mkdir()
    implementation = {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted((ROOT / 'hpcm_bench').glob('*.py'))}

    import numpy as np
    from PIL import Image
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    digest = verify_checkpoint(ROOT, checkpoint)
    model = load_model(ROOT / 'third_party/lic-hpcm', checkpoint, ROOT / '.runtime/hpcm-native')
    native = native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__) for name in ['_CXX', 'unbounded_ans']}, ROOT / '.runtime/hpcm-native/build.json')
    records = []
    first_file = None
    for item in items:
        before = gpu_state()
        with Image.open(ROOT / item['path']) as source:
            image = torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        original_hw = tuple(image.shape[-2:])
        if list(original_hw) != item['hw']:
            raise RuntimeError(f"Manifest dimensions differ: {item['path']}")
        padded = pad_image(image)
        encoded, encode_audit = audit_roundtrip(model, padded)
        blob = pack_bitstream(encoded, original_hw, padded.shape[-2:], digest)
        file_path = output / 'files' / f"kodim{item['id']:02d}.hpcm"
        file_path.write_bytes(blob)
        encoded = unpack_bitstream(file_path.read_bytes(), digest)
        reference = decode_evidence(model, encoded)
        reference_image = crop_image(reference['reconstruction'], original_hw).clone()
        for name in VARIANTS:
            with decoder_variant(model, name):
                for _ in range(2):
                    assert_evidence(reference, decode_evidence(model, encoded))
        del reference
        samples = {name: [] for name in VARIANTS}
        peaks = {name: 0 for name in VARIANTS}
        rounds = []

        def decode():
            return crop_image(model.decompress(encoded['strings'], encoded['shape'])['x_hat'], original_hw)

        with torch.inference_mode():
            for name in VARIANTS:
                with decoder_variant(model, name):
                    for _ in range(args.warmup):
                        decode()
            torch.cuda.synchronize()
            for round_index in range(args.rounds):
                offset = round_index % len(VARIANTS)
                order = VARIANTS[offset:] + VARIANTS[:offset]
                round_samples = {}
                for name in order:
                    with decoder_variant(model, name):
                        torch.cuda.reset_peak_memory_stats()
                        values = []
                        for _ in range(args.per_round):
                            torch.cuda.synchronize()
                            start = time.perf_counter_ns()
                            result = decode()
                            torch.cuda.synchronize()
                            values.append((time.perf_counter_ns() - start) / 1_000_000)
                            if not torch.equal(result, reference_image):
                                raise RuntimeError(f"Measured decode changed reconstruction: {item['path']} / {name}")
                        peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated())
                    samples[name].extend(values)
                    round_samples[name] = values
                rounds.append({'order': order, 'samples_ms': round_samples,
                               'paired_speedups': relative_speedups({name: statistics.median(values) for name, values in round_samples.items()})})
        variants = {name: {**summarize_ms(samples[name]), 'samples_ms': samples[name],
                           'peak_allocated_gpu_bytes': peaks[name], 'timed_reconstructions_checked': len(samples[name])}
                    for name in VARIANTS}
        row = {'id': item['id'], 'image': item['path'], 'split': item['split'], 'sha256': item['sha256'],
               'original_hw': original_hw, 'padded_hw': tuple(padded.shape[-2:]),
               'payload_bytes': sum(map(len, encoded['strings'])), 'container_bytes': file_path.stat().st_size,
               'container_bpp': file_path.stat().st_size * 8 / (original_hw[0] * original_hw[1]),
               'file_sha256': sha256_file(file_path), 'file': str(file_path.relative_to(output)),
               'encoded_audit': encode_audit, 'all_variants_exact': True, 'all_timed_reconstructions_exact': True,
               'variants': variants, 'rounds': rounds,
               'speedups': relative_speedups({name: values['median_ms'] for name, values in variants.items()}),
               'gpu_before': before, 'gpu_after': gpu_state()}
        records.append(row)
        (output / f"kodim{item['id']:02d}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
        pixels = reference_image[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
        Image.fromarray(pixels).save(output / 'files' / f"kodim{item['id']:02d}-decoded.png")
        (output / 'progress.json').write_text(json.dumps({'complete': False, 'completed_images': len(records), 'expected_images': len(items)}))
        if first_file is None:
            first_file = file_path
        ratio = variants['upstream']['median_ms'] / variants['fusion-overlap']['median_ms']
        print(f"{item['id']:02d} {item['split']}: original={variants['upstream']['median_ms']:.2f} ms, overlap={variants['fusion-overlap']['median_ms']:.2f} ms, ratio={ratio:.4f}x", flush=True)

    profile_result = None
    if args.profile:
        first = unpack_bitstream(first_file.read_bytes(), digest)
        profile_result = profile_overlap(model, first, first['original_hw'], output)
    verify_baseline(ROOT)
    for path, expected in implementation.items():
        if sha256_file(ROOT / path) != expected:
            raise RuntimeError(f'Implementation changed during measurement: {path}')
    report = {'complete': True, 'evidence': 'real-photograph-repeated-evaluation', 'source_commit': verify_upstream(ROOT / 'third_party/lic-hpcm'),
              'implementation_sha256': implementation, 'dataset_manifest_sha256': sha256_file(manifest_path),
              'checkpoint_sha256': digest, 'native': native, 'python': platform.python_version(),
              'packages': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'scipy', 'Pillow', 'einops']},
              'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(), 'cpu_threads': 1, 'interop_threads': 1,
              'warmup_per_variant': args.warmup, 'rounds': args.rounds, 'samples_per_round': args.per_round,
              'timing_scope': 'synchronized in-memory real decoder through crop; file I/O, encode, audits and profiler excluded',
              'profile': profile_result, 'summary': summarize_experiment(records), 'images': records}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (output / 'progress.json').write_text(json.dumps({'complete': True, 'completed_images': len(records), 'expected_images': len(items)}))
    with (output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image', 'split', 'upstream_median_ms', 'serial_control_median_ms', 'overlap_median_ms', 'overlap_speedup_vs_upstream', 'overlap_speedup_vs_serial_control', 'container_bytes'])
        for row in records:
            timing = row['variants']
            writer.writerow([row['image'], row['split'], *(timing[name]['median_ms'] for name in VARIANTS),
                             row['speedups']['vs_upstream']['fusion-overlap'], row['speedups']['vs_serial_control']['fusion-overlap'], row['container_bytes']])
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
