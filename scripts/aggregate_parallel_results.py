#!/usr/bin/env python3
"""Aggregate repeated parallel-decoding measurements (one report per fresh process).

Samples are never pooled across processes: every statistic is computed inside one process, then
summarized as median/min/max across processes. Failures are copied, never repaired or dropped; a variant
with a failure carries no numbers. Inconsistent sources abort with a nonzero exit.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMING_RATE = '0.0067'
TILED_VARIANTS = ('tiled-1', 'tiled-2', 'tiled-4', 'lockstep-4')
MIB = 1 << 20
VARIANTS = ['serial-session', 'upstream-serial', 'native-serial', 'engine-1', 'threads-2', 'threads-3', 'threads-4',
            'lockstep-2', 'lockstep-4', 'processes-2', 'processes-4']  # output order; producers append audit-invalid ones last
NO_SPLIT_NOTE = 'no split labels in manifest; development photos not held out'


class Inconsistent(Exception):
    pass


def rng(values):
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def same(values, what):
    first = values[0]
    if any(v != first for v in values[1:]):
        raise Inconsistent(f'{what} differs between processes: {values}')
    return first


def load(dirs):
    """Returns (processes [(dir, report)], aborted failure records). Neither file present is an error."""
    reports, aborted = [], []
    for d in map(Path, dirs):
        if (d / 'aborted.json').exists():
            aborted.append({'source': str(d), 'kind': 'aborted', 'detail': json.loads((d / 'aborted.json').read_text())})
        elif (d / 'report.json').exists():
            reports.append((str(d), json.loads((d / 'report.json').read_text())))
        else:
            raise Inconsistent(f'{d} holds neither report.json nor aborted.json')
    return reports, aborted


def revisions(reports):
    found = sorted({r['source_revision'] for _, r in reports})
    return found, ([f'git revisions differ between processes: {found}'] if len(found) > 1 else [])


def file_digests(directory):
    root = Path(directory) / 'files'
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()}


def aggregate_kodak(dirs):
    reports, aborted = load(dirs)
    if not reports:
        raise Inconsistent('no complete Kodak process')
    same([r['checkpoint_sha256'] for _, r in reports], 'checkpoint digest')
    same([r['splits'] for _, r in reports], 'photo splits')
    found_names = same([sorted(r['variants']) for _, r in reports], 'variant set')
    names = [v for v in VARIANTS if v in found_names] + [v for v in found_names if v not in VARIANTS]
    same([sorted(r['lockstep_audit']) for _, r in reports], 'lock-step audit set')
    digests = [file_digests(d) for d, _ in reports]
    for (d, _), dig in zip(reports, digests):
        if not any(k.endswith('.hpcm') for k in dig):
            raise Inconsistent(f'{d} has no files/*.hpcm to compare')
    same(digests, 'saved encoded files')
    identical = True if len(reports) > 1 else None  # one process compares nothing
    failures = [{**f, 'source': d} for d, r in reports for f in r['failures']] + aborted
    bad = {v: [f for f in failures if f.get('variant') == v] for v in names
           if any(f.get('variant') == v for f in failures) or any(not r['variants'][v]['exact'] for _, r in reports)}
    baseline = 'serial-session'
    splits = {}
    for split, ids in reports[0][1]['splits'].items():
        out = {}
        for v in names:
            if v in bad:
                invalid = sorted({r['variants'][v]['invalid'] for _, r in reports if r['variants'][v].get('invalid')})
                out[v] = {'exact': False, 'failures': bad[v], **({'invalid': '; '.join(invalid)} if invalid else {})}
                continue
            per = [r['variants'][v][split] for _, r in reports]
            entry = {'throughput_img_s': rng([p['throughput_img_s'] for p in per]),
                     'latency_p50_ms': rng([p['latency_p50_ms'] for p in per]),
                     'latency_p90_ms': rng([p['latency_p90_ms'] for p in per])}
            if baseline not in bad:  # same process, same split
                entry['speedup_vs_serial'] = rng([r['variants'][v][split]['throughput_img_s']
                                                  / r['variants'][baseline][split]['throughput_img_s'] for _, r in reports])
            out[v] = entry
        splits[split] = {'images': len(ids), 'variants': out}
    phases = {v: {p: rng([r['phase_breakdown_ms'][v][p] for _, r in reports]) for p in reports[0][1]['phase_breakdown_ms'][v]}
              for v in names if v not in bad and all(v in r['phase_breakdown_ms'] for _, r in reports)}
    lockstep = {k: all(r['lockstep_audit'][k]['exact'] for _, r in reports) and f'lockstep-{k}' not in bad
                for k in sorted(reports[0][1]['lockstep_audit'])}
    found, warnings = revisions(reports)
    return {'processes': len(reports), 'sources': [str(d) for d in dirs], 'source_revisions': found, 'warnings': warnings,
            'incomplete': bool(aborted) or any(not r['complete'] for _, r in reports),
            'encode_identical_across_processes': identical, 'splits': splits, 'lockstep_exact': lockstep,
            'phase_breakdown_ms': phases, 'failures': failures}


def tile_of(label):
    """(prefix, tile size) of a failure label such as 'tiled-4-t512'; whole and others give (label, None)."""
    m = re.fullmatch(r'(.+)-t(\d+)', label)
    return (m.group(1), m.group(2)) if m else (label, None)


def aggregate_tiled(dirs, dataset):
    reports, aborted = load(dirs)
    if not reports:
        raise Inconsistent(f'no complete {dataset} process')
    for rate in sorted({k for _, r in reports for k in r['checkpoint_sha256']}):  # timing-only runs hold only 0.0067
        same([r['checkpoint_sha256'][rate] for _, r in reports if rate in r['checkpoint_sha256']], f'checkpoint digest at {rate}')
    if any(TIMING_RATE not in r['checkpoint_sha256'] for _, r in reports):
        raise Inconsistent(f'a process lacks the {TIMING_RATE} checkpoint')
    same([r['tile_sizes'] for _, r in reports], 'tile sizes')
    tiles = [str(t) for t in reports[0][1]['tile_sizes']]
    rows = [r['photos'][TIMING_RATE] for _, r in reports]
    images = same([[p['image'] for p in rr] for rr in rows], 'photo set')
    labels = same([[p['split'] for p in rr] for rr in rows], 'photo split labels')
    compared = 0
    for pi, image in enumerate(images):
        for key in rows[0][pi]['rd']:
            compared += 1
            same([rr[pi]['rd'].get(key, {}).get('file_sha256') for rr in rows], f'{TIMING_RATE} file sha256 of {key} for {image}')
    failures = [{**f, 'source': d} for d, r in reports for f in r['failures']] + aborted
    names = ['whole'] + [f'{v}-t{t}' for t in tiles for v in TILED_VARIANTS]

    def hits(f):
        """Timing-rate failure record -> the timed variant names it removes."""
        if f.get('rate', TIMING_RATE) != TIMING_RATE or 'variant' not in f:
            return set()
        prefix, tile = tile_of(f['variant'])
        if prefix == 'whole':
            return set(names)
        if tile is None:
            return {f['variant']}
        # no encode, PSNR or serial-tiled reference: every variant of that tile size is unaudited
        return {f'{v}-t{tile}' for v in TILED_VARIANTS} if prefix in ('encode', 'psnr', 'tiled-1') else {f['variant']}

    bad = set().union(*map(hits, failures)) if failures else set()
    for rr in rows:
        for photo in rr:
            missing = [n for n in names if n not in bad and n not in photo['timing']['median_ms']]
            if missing:
                raise Inconsistent(f"{photo['image']} lacks timing for {missing} without a failure record")

    def block(tile, idx):
        out = {}
        for n in ['whole'] + [f'{v}-t{tile}' for v in TILED_VARIANTS]:
            short = n.removesuffix(f'-t{tile}')
            if n in bad:
                out[short] = {'failures': [f for f in failures if n in hits(f)]}
                continue
            ms = [[rr[i]['timing']['median_ms'][n] for i in idx] for rr in rows]
            ratios = [[rr[i]['timing']['median_ms'][n] / rr[i]['timing']['median_ms']['whole'] for i in idx] for rr in rows]
            out[short] = {'latency_ms': rng([statistics.median(m) for m in ms]),
                          'speedup_vs_whole': rng([1 / statistics.geometric_mean(r) for r in ratios])}
        return out

    full = next(((d, r) for d, r in reports if len(r['rates_run']) > 1), None)
    every = range(len(images))
    tile_sizes = {}
    for t in tiles:
        peaks = {n.removesuffix(f'-t{t}'): {k: x / MIB for k, x in rng([max(p['timing']['peak_gpu_bytes'][n] for p in rr) for rr in rows]).items()}
                 for n in ['whole'] + [f'{v}-t{t}' for v in TILED_VARIANTS] if n not in bad}
        bd = full[1]['rd'][f'tiled-{t}'] if full else {'table': [], 'bd_rate': {'undefined': 'no full (all-rate) run among the sources'}}
        tile_sizes[t] = {'variants': block(t, every), 'rd_table': bd['table'],
                         'bd_rate_percent': bd['bd_rate'].get('bd_rate_percent'), 'bd_rate_undefined': bd['bd_rate'].get('undefined'),
                         'peak_memory_mib': peaks}
    split_idx = {'all': list(range(len(images)))}
    for i, label in enumerate(labels):
        if label is not None:
            split_idx.setdefault(label, []).append(i)
    found, warnings = revisions(reports)
    result = {'images': len(images), 'processes': len(reports), 'sources': [str(d) for d in dirs], 'incomplete':
              bool(aborted) or any(not r['complete'] for _, r in reports), 'tile_sizes': tile_sizes,
              'splits': {s: {'images': len(ix), 'tile_sizes': {t: {'variants': block(t, ix)} for t in tiles}} for s, ix in split_idx.items()},
              'rd_source': full[0] if full else None, 'source_revisions': found, 'warnings': warnings,
              'encode_identical_across_processes': True if len(reports) > 1 and compared else None}  # a differing digest raised above
    if all(label is None for label in labels):
        result['split_note'] = NO_SPLIT_NOTE
    return result, failures


def write_new(path, data):
    with open(path, 'x') as f:  # refuses to overwrite
        f.write(json.dumps(data, indent=2) + '\n')


def few(n, what):
    return [f'{what}: only {n} complete process(es); fewer than 3'] if n < 3 else []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('kodak', 'clic', 'tecnick'):
        parser.add_argument(f'--{name}', nargs='+', default=[], metavar='DIR')
    parser.add_argument('--label', required=True)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results', help='default results/; the development run uses the scratchpad')
    args = parser.parse_args(argv)
    targets = {'kodak': args.output_dir / 'parallel-decoding-aggregate-20261127.json',
               'tiled': args.output_dir / 'tiled-decoding-aggregate-20261127.json'}
    wanted = [k for k, on in (('kodak', args.kodak), ('tiled', args.clic or args.tecnick)) if on]
    if not wanted:
        parser.error('give at least one of --kodak, --clic, --tecnick')
    for k in wanted:
        if targets[k].exists():
            sys.exit(f'refusing to overwrite {targets[k]}')
    try:
        outputs = {}
        if args.kodak:
            kodak = aggregate_kodak(args.kodak)
            kodak['warnings'] += few(kodak['processes'], 'Kodak')
            outputs['kodak'] = {'label': args.label, **kodak}
        if args.clic or args.tecnick:
            datasets, failures, warnings = {}, [], []
            for name, dirs in (('clic', args.clic), ('tecnick', args.tecnick)):
                if dirs:
                    datasets[name], f = aggregate_tiled(dirs, name)
                    failures += [{**x, 'dataset': name} for x in f]
                    warnings += datasets[name]['warnings'] + few(datasets[name]['processes'], name)
            outputs['tiled'] = {'label': args.label, 'processes': min(d['processes'] for d in datasets.values()),
                                'datasets': datasets, 'warnings': warnings, 'failures': failures}
    except Inconsistent as error:
        sys.exit(f'INCONSISTENT SOURCES: {error}')
    for k, data in outputs.items():  # nothing is written unless every aggregate computed
        write_new(targets[k], data)


if __name__ == '__main__':
    main()
