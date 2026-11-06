"""Full saved-photograph decoder comparison against strong native serial controls.

Table preparation is measured separately. Timers include synchronized complete
model decompression and image cropping, with exact checks after each timer.
"""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import time

from .baseline import audit_roundtrip, pad_image
from .bitstream import unpack_bitstream
from .evaluate import gpu_state
from .measurement import comparison_identity, session_state
from .protocol import native_provenance, sha256_file, summarize_ms
from .stage_corpus import ROOT, verify_working
from .stage_study import provenance
from .validation import assert_evidence
from hpcm_codec import CodecSession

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--study', type=Path, help='Optional historical development selection record; integrated lookup is explicitly binary')
    parser.add_argument('--dataset', choices=['all', 'kodak', 'clic'], default='all')
    args = parser.parse_args()
    study_digest = sha256_file(args.study) if args.study else None
    if args.study and json.loads(args.study.read_text())['selected_lookup'] != 'binary':
        parser.error('The integrated native controls use explicit binary lookup')
    lookup = 'binary'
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
    session = CodecSession()
    identity = comparison_identity(torch)
    model, runtime, digest = session.model, session.runtime, session.checkpoint_sha256
    preparation_ms = session.table_preparation_ms
    initial = provenance(runtime.backend)
    source_files = sorted(path for package in ['hpcm_bench', 'hpcm_codec'] for path in (ROOT / package).glob('*.py'))
    implementation = {str(path.relative_to(ROOT)): sha256_file(path) for path in source_files}
    # A report's source commit must identify the actual shared runtime, not
    # merely whichever historical baseline happens to be checked out.
    revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    for name, value in implementation.items():
        committed = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{revision}:{name}'])
        if hashlib.sha256(committed).hexdigest() != value:
            raise RuntimeError('Commit runtime changes before a release benchmark: ' + name)
    manifests = {name: json.loads((ROOT / path).read_text()) for name, path in [
        ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]}
    items = select_items(manifests, args.dataset)
    manifest_hashes = {name: sha256_file(ROOT / path) for name, path in [
        ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]}
    (output / 'source-snapshot').mkdir()
    for name in implementation:
        snapshot = output / 'source-snapshot' / name
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / name).read_bytes())
    reference_native = native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__)
        for name in ['_CXX', 'unbounded_ans']}, ROOT / '.runtime/hpcm-native/build.json')
    metadata = {**identity, 'session_started': session_state(),
                'checkpoint_sha256': digest,
                'timing_protocol': {'backends': NAMES, 'warmup_per_backend': 10,
                    'rounds': 6, 'samples_per_round': 5, 'order': 'rotating',
                    'timer': 'perf_counter_ns', 'synchronization': 'cuda-before-and-after',
                    'scope': 'synchronized public CodecSession.decode including container parsing, operation gate and backend dispatch; file I/O, encoding, auditing and setup excluded'},
                'dataset': args.dataset, 'expected_images': len(items),
                'lookup': lookup, 'selection_study_sha256': study_digest,
                'source_revision': revision, 'decoder_entrypoint': 'hpcm_codec.CodecSession.decode',
                'session_setup_ms': session.setup_ms,
                'upstream_validation': 'bounded native preflight once per new file identity; timed repeats retain full original decode after warm-up',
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
        original_encoded, audit = audit_roundtrip(model, padded)
        file_path = output / 'files' / f'{dataset}-{number:02d}.hpcm'
        encode_metadata = session.encode_file(image_path, file_path)
        blob = file_path.read_bytes()
        encoded = unpack_bitstream(blob, digest)
        if encoded['strings'] != original_encoded['strings'] or tuple(encoded['shape']) != tuple(original_encoded['shape']):
            raise RuntimeError('Public encoder differs from the preserved reference encoder')
        reference = session.decode(blob, backend='upstream', audit=True)
        for name in NAMES:
            actual = session.decode(blob, backend=name, audit=True)
            assert_evidence(reference.evidence, actual.evidence)
        expected = reference.image.clone()
        del reference, actual
        samples = {name: [] for name in NAMES}
        rounds = []
        peaks = {name: 0 for name in NAMES}
        with torch.inference_mode():
            for name in NAMES:
                for _ in range(10):
                    session.decode(blob, backend=name)
            torch.cuda.synchronize()
            for round_index in range(6):
                offset = round_index % 3
                order = NAMES[offset:] + NAMES[:offset]
                values = {}
                for name in order:
                    values[name] = []
                    torch.cuda.reset_peak_memory_stats()
                    for _ in range(5):
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        actual = session.decode(blob, backend=name).image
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
               'public_encode_metadata': encode_metadata,
               'all_variants_exact': True, 'timed_reconstructions_checked': 90,
               'gpu_before': before, 'gpu_after': gpu_state(), 'rounds': rounds,
               'variants': {name: {**summarize_ms(values), 'samples_ms': values,
                                   'peak_allocated_gpu_bytes': peaks[name]} for name, values in samples.items()}}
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
    if comparison_identity(torch) != identity or sha256_file(session.paths.checkpoint) != digest:
        raise RuntimeError('Measurement environment or checkpoint changed during run')
    if any(sha256_file(ROOT / path) != manifest_hashes[name] for name, path in [
            ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]):
        raise RuntimeError('Photograph manifest changed during run')
    if initial != provenance(runtime.backend) or any(sha256_file(ROOT / name) != value for name, value in implementation.items()):
        raise RuntimeError('Implementation changed during run')
    if reference_native != native_provenance({name: Path(sys.modules[f'src.entropy_models.{name}'].__file__)
            for name in ['_CXX', 'unbounded_ans']}, ROOT / '.runtime/hpcm-native/build.json'):
        raise RuntimeError('Reference native binaries changed during measurement')
    if args.study and sha256_file(args.study) != study_digest:
        raise RuntimeError('Selection study changed during measurement')
    report = {**metadata,
              'session_finished': session_state(),
              'scope': 'synchronized public CodecSession.decode including container parsing, operation gate and backend dispatch; file I/O, encoding, auditing and setup excluded',
              'summary': summary, 'separate_profiles': {}, 'images': records}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
