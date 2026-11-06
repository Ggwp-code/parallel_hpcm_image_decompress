"""Audit real saved measurements, including partial interrupted experiments.

This never turns a partial run into a completed one. Results retain source-run
completion status and per-image same-session controls.
"""

import argparse
import json
import math
from pathlib import Path
import statistics

from .bitstream import unpack_bitstream
from .protocol import sha256_file, summarize_ms
from .stage_corpus import ROOT, verify_working

NAMES = ['upstream', 'native-serial', 'native-overlap']


def validate_record(row, run):
    if not row['all_variants_exact'] or row['timed_reconstructions_checked'] != 90:
        raise ValueError('Every timed reconstruction must have a recorded exact check')
    rounds = row['rounds']
    if len(rounds) != 6:
        raise ValueError('Six complete rotated rounds are required')
    flattened = {name: [] for name in NAMES}
    for index, entry in enumerate(rounds):
        offset = index % 3
        if entry['order'] != NAMES[offset:] + NAMES[:offset]:
            raise ValueError('Timing order differs from the rotated protocol')
        if set(entry['samples_ms']) != set(NAMES):
            raise ValueError('Missing same-session control')
        for name in NAMES:
            values = entry['samples_ms'][name]
            if len(values) != 5:
                raise ValueError('Each control requires five samples per round')
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError('Latencies must be positive and finite')
            flattened[name].extend(values)
    for name, values in flattened.items():
        actual = row['variants'][name]
        if actual['samples_ms'] != values or any(actual[key] != value for key, value in summarize_ms(values).items()):
            raise ValueError('Latency summary differs from recorded raw samples')
    path = run / row['file']
    if sha256_file(path) != row['file_sha256'] or path.stat().st_size != row['container_bytes']:
        raise ValueError('Compressed file identity differs from the measurement')
    digest = json.loads((ROOT / 'results/baseline/report.json').read_text())['checkpoint_sha256']
    encoded = unpack_bitstream(path.read_bytes(), digest)
    if list(encoded['original_hw']) != row['original_hw']:
        raise ValueError('File dimensions differ from recorded photograph')
    if sha256_file(ROOT / row['image']) != row['image_sha256']:
        raise ValueError('Photograph identity differs from the measurement')


def verify_run_metadata(run):
    metadata_path, report_path = run / 'run.json', run / 'report.json'
    if not metadata_path.is_file():
        if report_path.exists():
            raise ValueError('A final report requires matching run metadata')
        return {'metadata_verified': False, 'verified_final_report': False}
    metadata = json.loads(metadata_path.read_text())
    required = {'implementation_sha256', 'provenance', 'reference_native', 'expected_images', 'dataset'}
    if not required.issubset(metadata):
        raise ValueError('Incomplete run metadata')
    implementation = metadata['implementation_sha256']
    if not implementation:
        raise ValueError('Missing implementation identity')
    for name, digest in implementation.items():
        if Path(name).parent.as_posix() not in ['hpcm_bench', 'hpcm_codec']:
            raise ValueError('Unexpected source snapshot path')
        snapshot = run / 'source-snapshot' / name
        if not snapshot.is_file() and Path(name).parent.as_posix() == 'hpcm_bench':
            snapshot = run / 'source-snapshot' / Path(name).name  # Historical single-package layout.
        if not snapshot.is_file() or sha256_file(snapshot) != digest:
            raise ValueError('Source snapshot differs from run metadata')
    if not report_path.is_file():
        return {'metadata_verified': True, 'verified_final_report': False}
    report = json.loads(report_path.read_text())
    if any(report.get(key) != value for key, value in metadata.items()):
        raise ValueError('Final report differs from run metadata')
    records = [json.loads(path.read_text()) for path in sorted(run.glob('photo-*.json'))]
    if len(records) != metadata['expected_images'] or report.get('images') != records:
        raise ValueError('Final report differs from saved photograph records')
    for row in records:
        validate_record(row, run)
    return {'metadata_verified': True, 'verified_final_report': True}


def analyze(run, dataset):
    verify_working()
    state = verify_run_metadata(run)
    manifest_path = ROOT / ('docs/kodak-manifest.json' if dataset == 'kodak' else 'docs/clic2020-native-manifest.json')
    manifest = json.loads(manifest_path.read_text())['images']
    expected = manifest if dataset == 'kodak' else manifest[:8]
    by_path = {item['path']: item for item in expected}
    records = []
    source_hashes = {}
    for path in sorted(run.glob('photo-*.json')):
        row = json.loads(path.read_text())
        if row['dataset'] != dataset:
            continue
        if row['image'] not in by_path or row['split'] != by_path[row['image']]['split']:
            raise ValueError('Unexpected photograph or split')
        if row['image_sha256'] != by_path[row['image']]['sha256']:
            raise ValueError('Photograph hash differs from the fixed manifest')
        validate_record(row, run)
        source_hashes[path.name] = sha256_file(path)
        records.append(row)
    if len(records) != len(expected) or {row['image'] for row in records} != set(by_path):
        raise ValueError(f'Complete {dataset} set is required; found {len(records)} of {len(expected)}')
    summaries = {}
    for split in ['development', 'reporting']:
        rows = [row for row in records if row['split'] == split]
        speedups = {name: statistics.geometric_mean(row['variants']['upstream']['median_ms'] / row['variants'][name]['median_ms'] for row in rows) for name in NAMES}
        summaries[split] = {'images': len(rows), 'speedup_vs_upstream': speedups,
            'latency_reduction_percent_vs_upstream': {name: 100 * (1 - 1 / speedup) for name, speedup in speedups.items()},
            'overlap_speedup_vs_native_serial': statistics.geometric_mean(row['variants']['native-serial']['median_ms'] / row['variants']['native-overlap']['median_ms'] for row in rows)}
    snapshots = {str(path.relative_to(run / 'source-snapshot')): sha256_file(path) for path in sorted((run / 'source-snapshot').rglob('*.py'))}
    return {'dataset': dataset, 'source_run': str(run), 'source_run_completed': state['verified_final_report'],
            'final_provenance_guard_executed': state['verified_final_report'],
            'run_metadata_verified': state['metadata_verified'],
            'limitation': 'One session per source run. An interrupted source run lacks its final provenance guard; recovered rows are provisional.',
            'same_session_controls_per_image': True, 'manifest_sha256': sha256_file(manifest_path),
            'source_record_sha256': source_hashes, 'source_snapshot_sha256': snapshots,
            'images': len(records), 'timed_reconstructions_checked': sum(row['timed_reconstructions_checked'] for row in records),
            'summary': summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--dataset', required=True, choices=['kodak', 'clic'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.run.resolve(), args.dataset)
    with args.output.open('x') as target:
        target.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
