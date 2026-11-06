"""Full saved-photograph decoder comparison against strong native serial controls.

Table preparation is measured separately. Timers include synchronized complete
model decompression and image cropping, with exact checks after each timer.
"""

import argparse
from contextlib import contextmanager
import json
import os
import platform
from pathlib import Path
import statistics
import sys
import time

from .baseline import audit_roundtrip, crop_image, load_model, pad_image
from .bitstream import pack_bitstream, unpack_bitstream
from .evaluate import gpu_state, profile_overlap
from .native_runtime import NativeRuntime, native_backend
from .protocol import native_provenance, sha256_file, summarize_ms
from .stage_corpus import ROOT, verify_working
from .stage_study import provenance
from .validation import assert_evidence, decode_evidence, verify_checkpoint
from .variants import decoder_variant

NAMES = ['upstream', 'native-serial', 'native-overlap']


def select_items(manifests, dataset):
    if dataset not in ['all', 'kodak', 'clic']:
        raise ValueError('Unknown dataset')
    kodak = manifests['kodak']['images']
    clic = manifests['clic']['images'][:8]
    if [item['id'] for item in kodak] != list(range(1, 25)):
        raise RuntimeError('Full fixed Kodak set required')
    if len(clic) != 8 or sorted(item['split'] for item in clic) != ['development'] * 2 + ['reporting'] * 6:
        raise RuntimeError('Full fixed native-resolution CLIC selection required')
    return ( [('kodak', item) for item in kodak] if dataset in ['all', 'kodak'] else [] ) + (
        [('clic', item) for item in clic] if dataset in ['all', 'clic'] else [])


@contextmanager
def configuration(model, runtime, name):
    if name == 'upstream':
        yield
    else:
        with native_backend(model, runtime):
            if name == 'native-overlap':
                with decoder_variant(model, 'fusion-overlap'):
                    yield
            else:
                yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--study', required=True, type=Path)
    parser.add_argument('--dataset', choices=['all', 'kodak', 'clic'], default='all')
    args = parser.parse_args()
    study_digest = sha256_file(args.study)
    study = json.loads(args.study.read_text())
    if 'interleaved' not in study.get('timing_order', ''):
        parser.error('Use a balanced, interleaved development study')
    lookup = study['selected_lookup']
    verify_working()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'files').mkdir()
    import numpy as np
    from PIL import Image
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    digest = verify_checkpoint(ROOT, checkpoint)
    model = load_model(ROOT / 'third_party/lic-hpcm', checkpoint, ROOT / '.runtime/hpcm-native')
    start = time.perf_counter_ns()
    runtime = NativeRuntime(model, lookup)
    torch.cuda.synchronize()
    preparation_ms = (time.perf_counter_ns() - start) / 1e6
    initial = provenance(runtime.backend)
    if initial != study['provenance']:
        raise RuntimeError('Selection study used different implementation or corpus')
    implementation = {str(p.relative_to(ROOT)): sha256_file(p) for p in (ROOT / 'hpcm_bench').glob('*.py')}
    manifests = {name: json.loads((ROOT / path).read_text()) for name, path in [
        ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]}
    items = select_items(manifests, args.dataset)
    manifest_hashes = {name: sha256_file(ROOT / path) for name, path in [
        ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]}
    (output / 'source-snapshot').mkdir()
    for name in implementation:
        (output / 'source-snapshot' / Path(name).name).write_bytes((ROOT / name).read_bytes())
    reference_native = native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__)
        for name in ['_CXX', 'unbounded_ans']}, ROOT / '.runtime/hpcm-native/build.json')
    metadata = {'dataset': args.dataset, 'expected_images': len(items),
                'lookup': lookup, 'selection_study_sha256': study_digest,
                'provenance': initial, 'reference_native': reference_native,
                'implementation_sha256': implementation, 'manifest_sha256': manifest_hashes,
                'table_preparation_ms': preparation_ms,
                'table_memory_bytes': sum(table.memory_bytes for table, _ in runtime.tables.values()),
                'platform': platform.platform(), 'cpu_affinity': sorted(os.sched_getaffinity(0)),
                'omp_wait_policy': os.environ.get('OMP_WAIT_POLICY'),
                'omp_dynamic': os.environ.get('OMP_DYNAMIC'),
                'torch_version': torch.__version__, 'cuda_version': torch.version.cuda}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    records = []
    traces = {}
    for number, (dataset, item) in enumerate(items):
        image_path = ROOT / item['path']
        if sha256_file(image_path) != item['sha256']:
            raise RuntimeError(f'Photo identity changed: {image_path}')
        before = gpu_state()
        with Image.open(image_path) as image:
            array = np.array(image.convert('RGB'), copy=True)
        original = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        original_hw = tuple(original.shape[-2:])
        if list(original_hw) != item['hw']:
            raise RuntimeError('Native photograph dimensions changed')
        padded = pad_image(original)
        encoded, audit = audit_roundtrip(model, padded)
        file_path = output / 'files' / f'{dataset}-{number:02d}.hpcm'
        file_path.write_bytes(pack_bitstream(encoded, original_hw, padded.shape[-2:], digest))
        encoded = unpack_bitstream(file_path.read_bytes(), digest)
        reference = decode_evidence(model, encoded)
        for name in NAMES:
            with configuration(model, runtime, name):
                assert_evidence(reference, decode_evidence(model, encoded))
        expected = crop_image(reference['reconstruction'], original_hw).clone()
        del reference
        samples = {name: [] for name in NAMES}
        rounds = []
        peaks = {name: 0 for name in NAMES}
        def decode():
            return crop_image(model.decompress(encoded['strings'], encoded['shape'])['x_hat'], original_hw)
        with torch.inference_mode():
            for name in NAMES:
                with configuration(model, runtime, name):
                    for _ in range(10):
                        decode()
            torch.cuda.synchronize()
            for round_index in range(6):
                offset = round_index % 3
                order = NAMES[offset:] + NAMES[:offset]
                values = {}
                for name in order:
                    values[name] = []
                    with configuration(model, runtime, name):
                        torch.cuda.reset_peak_memory_stats()
                        for _ in range(5):
                            torch.cuda.synchronize()
                            start = time.perf_counter_ns()
                            actual = decode()
                            torch.cuda.synchronize()
                            values[name].append((time.perf_counter_ns() - start) / 1e6)
                            if not torch.equal(actual, expected):
                                raise RuntimeError(f'Timed reconstruction differs: {image_path}, {name}')
                        peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated())
                    samples[name].extend(values[name])
                rounds.append({'order': order, 'samples_ms': values})
        row = {'dataset': dataset, 'image': item['path'], 'split': item['split'],
               'image_sha256': item['sha256'], 'original_hw': original_hw, 'padded_hw': list(padded.shape[-2:]),
               'container_bytes': file_path.stat().st_size, 'file_sha256': sha256_file(file_path),
               'file': str(file_path.relative_to(output)), 'encoded_audit': audit,
               'all_variants_exact': True, 'timed_reconstructions_checked': 90,
               'gpu_before': before, 'gpu_after': gpu_state(), 'rounds': rounds,
               'variants': {name: {**summarize_ms(values), 'samples_ms': values,
                                   'peak_allocated_gpu_bytes': peaks[name]} for name, values in samples.items()}}
        if dataset not in traces:
            trace_output = output / f'profile-{dataset}'
            trace_output.mkdir()
            with native_backend(model, runtime):
                traces[dataset] = profile_overlap(model, encoded, original_hw, trace_output)
        records.append(row)
        (output / f'photo-{number:02d}.json').write_text(json.dumps(row, indent=2) + '\n')
        print(f"{dataset} {number+1}/{len(items)}: " + ', '.join(f"{name} {row['variants'][name]['median_ms']:.2f} ms" for name in NAMES), flush=True)
        del original, padded, expected, actual
    summary = {}
    for dataset in sorted({row['dataset'] for row in records}):
        summary[dataset] = {}
        for split in ['development', 'reporting']:
            rows = [row for row in records if row['dataset'] == dataset and row['split'] == split]
            summary[dataset][split] = {'images': len(rows), 'speedup_vs_upstream': {
                name: statistics.geometric_mean(row['variants']['upstream']['median_ms'] / row['variants'][name]['median_ms'] for row in rows) for name in NAMES},
                'overlap_speedup_vs_native_serial': statistics.geometric_mean(row['variants']['native-serial']['median_ms'] / row['variants']['native-overlap']['median_ms'] for row in rows)}
    verify_working()
    if initial != provenance(runtime.backend) or any(sha256_file(ROOT / name) != value for name, value in implementation.items()):
        raise RuntimeError('Implementation changed during run')
    if reference_native != native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__)
            for name in ['_CXX', 'unbounded_ans']}, ROOT / '.runtime/hpcm-native/build.json'):
        raise RuntimeError('Reference native binaries changed during measurement')
    if sha256_file(args.study) != study_digest:
        raise RuntimeError('Selection study changed during measurement')
    report = {**metadata, 'scope': 'synchronized complete single-image decoding; unchanged saved bitstreams; no training',
              'lookup': lookup, 'selection_study_sha256': study_digest,
              'table_preparation_ms': preparation_ms, 'table_memory_bytes': sum(table.memory_bytes for table, _ in runtime.tables.values()),
              'provenance': initial, 'implementation_sha256': implementation,
              'manifest_sha256': manifest_hashes, 'platform': platform.platform(),
              'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'omp_wait_policy': os.environ.get('OMP_WAIT_POLICY'),
              'omp_dynamic': os.environ.get('OMP_DYNAMIC'),
              'torch_version': torch.__version__, 'cuda_version': torch.version.cuda,
              'summary': summary, 'separate_profiles': traces, 'images': records}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
