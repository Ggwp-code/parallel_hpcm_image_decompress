"""Timeline and Amdahl analysis of the repeated Kodak parallel-decoding reports (CPU only, read-only).

Reads the `timeline`, `phase_breakdown_ms` and `variants` fields of each fresh-process report written by
scripts/evaluate_parallel_decoding.py. Timeline tuple: (phase, manifest index, start_ns, end_ns, worker), one
untimed pass per variant over all 24 photos. Every statistic is computed inside one process, then summarized
as {median, min, max} across processes; nothing is pooled across processes. Prints JSON.
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = [f'results/parallel-kodak-20261127-s{i}' for i in (1, 2, 3)]
DEFAULT_SPIKE = 'results/spike-concurrency-20261120/summary.json'
GPU_PHASES = ('hyper', 'prior', 'synthesis')
PHASES = ('hyper', 'prior', 'rans', 'synthesis')
THREADS = ('engine-1', 'threads-2', 'threads-3', 'threads-4')


def rng(values):
    values = list(values)
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def union_ns(intervals):
    total, end = 0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total, end = total + stop - start, stop
        elif stop > end:
            total, end = total + stop - end, stop
    return total


def amdahl(s, k):
    return 1 / (s + (1 - s) / k)


def karp_flatt(speedup, k):
    return (1 / speedup - 1 / k) / (1 - 1 / k)


def by_image(timeline):
    images = {}
    for phase, image, start, end, _ in timeline:
        images.setdefault(image, []).append((phase, start, end))
    return {i: sorted(ev, key=lambda e: e[1]) for i, ev in images.items()}


def one_process(report):
    if not (report['complete'] and report['final_guards_passed']):
        raise SystemExit('a report is incomplete or failed its final guards')
    tl, pb, out = report['timeline'], report['phase_breakdown_ms'], {}
    # Per-image phases of the one-worker engine, and prior time per latent step (steps 2..11).
    e1 = by_image(tl['engine-1'])
    for ev in e1.values():
        kinds = [p for p, _, _ in ev]
        assert (kinds.count('rans'), kinds.count('prior'), kinds.count('hyper'), kinds.count('synthesis')) == (12, 10, 2, 1)
    total = sum(pb['engine-1'][p] for p in PHASES)
    out['engine1_ms'] = {**{p: pb['engine-1'][p] for p in PHASES}, 'total': total}
    out['engine1_share'] = {p: pb['engine-1'][p] / total for p in PHASES}
    priors = [[(e - s) / 1e6 for p, s, e in ev if p == 'prior'] for ev in e1.values()]
    out['prior_step_ms'] = {str(n + 2): statistics.median(pr[n] for pr in priors) for n in range(10)}
    out['decode_ms'] = {n: pb[n]['decode'] for n in ('serial-session', 'processes-2', 'processes-4')}
    # Concurrency over each threaded timeline pass.
    for name in THREADS:
        t = tl[name]
        wall = max(x[3] for x in t) - min(x[2] for x in t)
        spans = [ev[-1][2] - ev[0][1] for ev in by_image(t).values()]
        out[f'{name}_pass'] = {
            'mean_images_in_flight': sum(spans) / wall,
            'share_no_gpu_phase_open': 1 - union_ns([(x[2], x[3]) for x in t if x[0] in GPU_PHASES]) / wall}
        out[f'{name}_stretch'] = {p: pb[name][p] / pb['engine-1'][p] for p in PHASES}
    # Lock-step chunks: the chunk's marks are repeated per item; rans is per item.
    chunks = {}
    for name in ('lockstep-2', 'lockstep-4'):
        t = tl[name]
        groups = {}
        for phase, image, start, end, _ in t:
            if phase == 'synthesis':
                groups.setdefault((start, end), []).append(image)
        assert sorted(i for items in groups.values() for i in items) == list(range(24)), name
        for items in groups.values():
            first = items[0]
            phase_ms = {p: sum(x[3] - x[2] for x in t if x[0] == p and x[1] == first) / 1e6 for p in GPU_PHASES}
            span = (max(x[3] for x in t if x[1] in items) - min(x[2] for x in t if x[1] in items)) / 1e6
            chunks.setdefault(len(items), []).append((phase_ms, span))
    out['lockstep_by_chunk_size'] = {str(b): {
        'chunks': len(rows),
        'prior_ms_per_image': statistics.median(r['prior'] / b for r, _ in rows),
        'gpu_side_ms_per_image': statistics.median(sum(r.values()) / b for r, _ in rows),
        'chunk_service_ms': statistics.median(s for _, s in rows)} for b, rows in sorted(chunks.items())}
    # Measured speedups (per process, vs serial-session) and the bracket.
    s_hi = 1 - pb['engine-1']['rans'] / total  # (a) every GPU-side phase serial
    s_lo = pb['engine-1']['synthesis'] / total  # (b) only synthesis serial
    out['amdahl'] = {'a_s': s_hi, 'b_s': s_lo,
                     **{f'a_K{k}': amdahl(s_hi, k) for k in (2, 3, 4)}, 'a_limit': 1 / s_hi,
                     **{f'b_K{k}': amdahl(s_lo, k) for k in (2, 3, 4)}, 'b_limit': 1 / s_lo}
    v = report['variants']
    for split in ('development', 'reporting'):
        sp = {k: v[f'threads-{k}'][split]['speedup_vs_baseline'] for k in (2, 3, 4)}
        tp = [v[n][split]['throughput_img_s'] for n in THREADS]
        p50 = [v[n][split]['latency_p50_ms'] for n in THREADS]
        out[split] = {**{f'speedup_K{k}': sp[k] for k in sp},
                      **{f'karp_flatt_K{k}': karp_flatt(sp[k], k) for k in sp},
                      **{f'gain_{a}_to_{b}': tp[i + 1] / tp[i] for i, (a, b) in enumerate(zip(THREADS, THREADS[1:]))},
                      **{f'p50_added_ms_{a}_to_{b}': p50[i + 1] - p50[i] for i, (a, b) in enumerate(zip(THREADS, THREADS[1:]))}}
    return out


def summarize(per):
    """Same keys as one process, each leaf a {median, min, max} across processes."""
    def walk(items):
        if isinstance(items[0], dict):
            return {k: walk([i[k] for i in items]) for k in items[0]}
        return rng(items)
    return walk(per)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', nargs='+', default=DEFAULT_REPORTS, help='Kodak run directories (one per process)')
    parser.add_argument('--spike', default=DEFAULT_SPIKE, help='development spike summary for the GPU-busy cross-check')
    args = parser.parse_args()
    assert union_ns([(0, 10), (5, 20), (30, 40)]) == 30  # overlap merged, gap kept
    assert abs(karp_flatt(amdahl(0.7, 4), 4) - 0.7) < 1e-12  # Karp-Flatt inverts Amdahl
    reports = [json.loads((ROOT / d / 'report.json').read_text()) for d in args.reports]
    if len({json.dumps(r['source_sha256'], sort_keys=True) for r in reports}) != 1:
        raise SystemExit('measured sources differ between processes')
    per = [one_process(r) for r in reports]
    result = {'sources': args.reports, 'processes': len(per), 'summary': summarize(per)}
    # Cross-check outside these timelines: the spike's GPU-busy share of one process as s.
    spike = json.loads((ROOT / args.spike).read_text())
    busy = [run['mean_gpu_util_pct'] / 100 for run in spike['runs'] if run['K'] == 1]
    measured = result['summary']['reporting']
    result['spike_cross_check'] = {
        'source': args.spike, 'gpu_busy_one_process': busy,
        **{f'predicted_K{k}': rng(amdahl(s, k) for s in busy) for k in (2, 3, 4)},
        'predicted_limit': rng(1 / s for s in busy),
        **{f'measured_vs_predicted_K{k}': rng(measured[f'speedup_K{k}']['median'] / amdahl(s, k) - 1 for s in busy)
           for k in (2, 3, 4)}}
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
