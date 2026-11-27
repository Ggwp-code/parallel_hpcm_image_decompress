"""Measured native entropy costs on actual HPCM photograph stage workloads.

These are CPU coder measurements, never claims of full-image decoder speedup.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np

from .bitstream import unpack_bitstream
from .protocol import native_provenance, sha256_file, summarize_ms
from .stage_corpus import ROOT, load_corpus, load_native, reference_ans, verify_working


def rotating_orders(names, repeats):
    names = list(names)
    if not names or len(set(names)) != len(names) or repeats < 1:
        raise ValueError('Timing cases must be unique and nonempty, with positive repeats')
    total = ((repeats + len(names) - 1) // len(names)) * len(names)
    return [names[i % len(names):] + names[:i % len(names)] for i in range(total)]


def check_output(actual, expected):
    if isinstance(expected, list):
        if len(actual) != len(expected):
            raise RuntimeError('Decoder output count differs from real stage references')
        for left, right in zip(actual, expected):
            np.testing.assert_array_equal(left, right)
    else:
        np.testing.assert_array_equal(actual, expected)


def measure_cases(calls, expected, warmup, repeats):
    orders = rotating_orders(calls, repeats)
    for _ in range(warmup):
        for call in calls.values():
            check_output(call(), expected)
    samples = {name: [] for name in calls}
    for order in orders:
        for name in order:
            start = time.perf_counter_ns()
            actual = calls[name]()
            samples[name].append((time.perf_counter_ns() - start) / 1_000_000)
            check_output(actual, expected)
    return {name: {**summarize_ms(values), 'samples_ms': values}
            for name, values in samples.items()}, orders


def measure(call, expected, warmup, repeats):
    return measure_cases({'case': call}, expected, warmup, repeats)[0]['case']


def provenance(backend):
    build = json.loads((ROOT / '.runtime/stage-ans/build.json').read_text())
    if sha256_file(Path(backend.__file__)) != build['binary_sha256']:
        raise RuntimeError('Loaded native binary differs from build metadata')
    if sha256_file(ROOT / 'native/stage_ans.cpp') != build['source_sha256']:
        raise RuntimeError('Native source differs from build metadata')
    reference = reference_ans()
    cxx_paths = list((ROOT / '.runtime/hpcm-native').glob('_CXX*.so'))
    if len(cxx_paths) != 1:
        raise RuntimeError('Exactly one reference CXX binary is required')
    original = native_provenance({'_CXX': cxx_paths[0],
        'unbounded_ans': Path(reference.__file__)}, ROOT / '.runtime/hpcm-native/build.json')
    return {'native_build': build, 'reference_native': original, 'source_sha256': {
        name: sha256_file(ROOT / name) for name in [
            'hpcm_bench/stage_study.py', 'hpcm_bench/stage_corpus.py',
            'scripts/build_stage_ans.py', 'docs/hpcm-stage-manifest.json']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 10 or args.repeats < 30:
        parser.error('Native feasibility requires >=10 warm-ups and >=30 measured repeats')
    corpus = load_corpus()
    backend, reference = load_native(), reference_ans()
    initial_provenance = provenance(backend)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with np.load(ROOT / corpus['tables']['path'], allow_pickle=False) as source:
        cdfs, lengths, offsets = [source[f'y_{name}'].copy() for name in ['cdf', 'lengths', 'offsets']]
    modes = ['linear', 'binary', 'lut']
    tables, construction = {}, {}
    for mode in modes:
        start = time.perf_counter_ns()
        tables[mode] = backend.CdfTable(cdfs, lengths, offsets, mode)
        construction[mode] = {'build_ms': (time.perf_counter_ns() - start) / 1_000_000, 'memory_bytes': tables[mode].memory_bytes}
    serial = []
    for photo_index, item in enumerate(corpus['images']):
        with np.load(ROOT / item['path'], allow_pickle=False) as source:
            indexes = [source[f'indexes_{i:02d}'].copy() for i in range(1, 12)]
            symbols = [source[f'symbols_{i:02d}'].copy() for i in range(1, 12)]
        encoded = unpack_bitstream((ROOT / item['source_file']).read_bytes(), corpus['checkpoint_sha256'])

        def old():
            decoder = reference.ubransDecoder()
            decoder.set_stream(encoded['strings'][0])
            return [decoder.decode_stream(index, cdfs, lengths, offsets) for index in indexes]

        calls = {'original': old}
        for mode in modes:
            def native(mode=mode):
                decoder = backend.Decoder(encoded['strings'][0])
                result = [decoder.decode(index, tables[mode]) for index in indexes]
                if not decoder.finished():
                    raise RuntimeError('Original real main stream not fully consumed')
                return result
            calls[mode] = native
        measured, orders = measure_cases(calls, symbols, args.warmup, args.repeats)
        control = measured.pop('original')
        results = measured
        serial.append({'id': item['id'], 'split': item['split'], 'original': control, 'native': results, 'orders': orders})
        print(f"Serial photo {item['id']:02d}: original {control['median_ms']:.3f} ms, LUT {results['lut']['median_ms']:.3f} ms", flush=True)
    development = [row for row in serial if row['split'] == 'development']
    best = min(modes, key=lambda mode: statistics.geometric_mean(row['native'][mode]['median_ms'] for row in development))
    print(f'Serial lookup selected on development data only: {best}', flush=True)
    table = tables[best]
    parallel = []
    for item in corpus['images']:
        stages = []
        with np.load(ROOT / item['path'], allow_pickle=False) as source:
            for stage in range(1, 12):
                symbols, indexes = source[f'symbols_{stage:02d}'].copy(), source[f'indexes_{stage:02d}'].copy()
                cases, calls = [], {}
                for count in [1, 2, 4, 8]:
                    boundaries = np.linspace(0, len(symbols), count + 1, dtype=int)
                    counts = np.diff(boundaries).astype(np.int32)
                    payloads = []
                    for a, b in zip(boundaries[:-1], boundaries[1:]):
                        encoder = reference.ubransEncoder()
                        encoder.encode_with_indexes(np.ascontiguousarray(symbols[a:b]), np.ascontiguousarray(indexes[a:b]), cdfs, lengths, offsets)
                        payloads.append(encoder.flush())
                    for workers in sorted(set([1, count])):
                        def run(workers=workers, payloads=payloads, counts=counts):
                            return backend.decode_many(payloads, indexes, counts, table, workers)
                        calls[f'{count}/{workers}'] = run
                    cases.append({'streams': count, 'symbol_counts': counts.tolist(),
                                  'stage_payload_bytes': sum(map(len, payloads)),
                                  'hypothetical_directory_bytes': count * 12})
                measured, orders = measure_cases(calls, symbols, args.warmup, args.repeats)
                for case in cases:
                    count = case['streams']
                    case['workers'] = {str(workers): measured[f'{count}/{workers}']
                                       for workers in sorted(set([1, count]))}
                stages.append({'stage': stage, 'symbols': len(symbols), 'cases': cases, 'orders': orders})
        parallel.append({'id': item['id'], 'split': item['split'], 'stages': stages})
        (output / f"photo{item['id']:02d}.json").write_text(json.dumps(parallel[-1], indent=2) + '\n')
        print(f"Parallel stage grid completed for real photo {item['id']:02d}", flush=True)
    summary = {}
    for split in ['development', 'reporting']:
        selected = [row for row in serial if row['split'] == split]
        summary[split] = {'images': len(selected), 'native_serial_speedup_vs_original': {
            mode: statistics.geometric_mean(row['original']['median_ms'] / row['native'][mode]['median_ms'] for row in selected) for mode in modes}}
    report = {'scope': 'CPU main entropy decoding only; not full decoder latency or complete-file feasibility',
              'selected_lookup': best, 'selection': 'lowest geometric mean native serial main time on development images only',
              'complete_container_bytes': None, 'tables': construction, 'summary': summary,
              'warmup': args.warmup, 'repeats': args.repeats, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'omp_wait_policy': os.environ.get('OMP_WAIT_POLICY'), 'omp_dynamic': os.environ.get('OMP_DYNAMIC'),
              'provenance': initial_provenance,
              'timing_order': 'all lookup controls and all stream/worker configurations interleaved with equally rotating positions; repeats rounded up to a full position cycle',
              'corpus_manifest_sha256': sha256_file(ROOT / 'docs/hpcm-stage-manifest.json'), 'serial': serial, 'parallel': parallel}
    verify_working()
    if provenance(backend) != initial_provenance:
        raise RuntimeError('Benchmark inputs or implementation changed during measurement')
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
