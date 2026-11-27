"""Part 1 throughput evaluation: multi-image parallel HPCM decoding on the full Kodak manifest.

Real encode of all 24 photographs, saved files, reread, exact reference decode (native-overlap, audit=True),
then same-session rotating throughput passes of: serial-session (the baseline: native-overlap, one image at a
time), the controls upstream-serial and native-serial, engine-1, threads-K, lockstep-K and the naive
multi-process control processes-K. Every timed output is compared with torch.equal against the reference
AFTER its timer. Development (IDs 1-6) and reporting splits are separate passes. A variant that mismatches or
raises is recorded (report.json failures, mismatches/*.pt) and dropped; the run then exits nonzero.
One process per output directory; repeat in fresh processes before any claim.
"""

import argparse
import contextlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from hpcm_bench.baseline import crop_image
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence
from hpcm_research.session import REGISTRY, ResearchHpcmSession

CHECKPOINT = 'hpcm-base-mse-0.0067'
MANIFEST = 'docs/kodak-manifest.json'
WARMUP_PASSES, PASSES = 2, 3
VARIANTS = ['serial-session', 'upstream-serial', 'native-serial', 'engine-1', 'threads-2', 'threads-3', 'threads-4',
            'lockstep-2', 'lockstep-4', 'processes-2', 'processes-4']
TIMEOUT_S = 600


def now():
    return time.monotonic_ns()


def _sync():
    torch.cuda.synchronize()


def upstream_decode(session, blob):
    """Stock upstream decode (unpack, model.decompress, crop); the blob already passed the native preflight."""
    if ('_hpcm_execution_variant' in session.model.__dict__
            or '_hpcm_native_backend' in sys.modules['src.entropy_models'].__dict__):
        raise RuntimeError('A session decoder patch is active; upstream-serial needs the unpatched model')
    encoded = unpack_bitstream(blob, session.checkpoint_sha256)
    return crop_image(session.model.decompress(encoded['strings'], encoded['shape'])['x_hat'], encoded['original_hw'])


class Serial:
    """One image at a time through decode(blob) -> image: serial-session (the baseline) and the controls."""

    def __init__(self, decode, blobs):
        self.decode, self.blobs = decode, blobs

    def run(self, indices, timeline=None):
        images, latencies = {}, []
        _sync()
        begin = now()
        for i in indices:
            start = now()
            try:
                images[i] = self.decode(self.blobs[i])
            except Exception as exc:  # e.g. OOM: recorded with its image after the pass
                images[i] = f'{type(exc).__name__}: {exc}'
            _sync()
            end = now()
            latencies.append((end - start) / 1e6)
            if timeline is not None:
                timeline.append(('decode', i, start, end, 0))
        return (now() - begin) / 1e6, images, latencies


class Engine:
    """ParallelDecoder.decode_all (workers>0) or decode_lockstep (batch>0) over a split."""

    def __init__(self, session, blobs, workers=0, batch=0):
        self.session, self.blobs, self.workers, self.batch = session, blobs, workers, batch
        self.decoder = None

    def __enter__(self):
        if self.workers:
            from hpcm_parallel.scheduler import ParallelDecoder
            self.decoder = ParallelDecoder(self.session, self.workers)
            self.decoder.__enter__()
        return self

    def __exit__(self, *exc):
        if self.decoder is not None:
            return self.decoder.__exit__(*exc)

    def run(self, indices, timeline=None):
        blobs = [self.blobs[i] for i in indices]
        sub = [] if timeline is not None else None
        _sync()
        begin = now()
        if self.workers:
            results = self.decoder.decode_all(blobs, timeline=sub)
        else:
            from hpcm_parallel.scheduler import decode_lockstep
            results = decode_lockstep(self.session, blobs, self.batch, timeline=sub)
        _sync()
        wall = (now() - begin) / 1e6
        if timeline is not None:
            for phase, item, start, end in sub:
                worker = results[item].get('worker') if isinstance(item, int) and 0 <= item < len(results) else None
                timeline.append((phase, indices[item] if isinstance(item, int) and 0 <= item < len(indices) else item,
                                 start, end, worker))
        # Lock-step items carry their chunk's span, so their latency is the chunk service time.
        latencies = [(r['end_ns'] - r['start_ns']) / 1e6 for r in results]
        return wall, {i: r['image'] if r['error'] is None else r['error'] for i, r in zip(indices, results)}, latencies


class Processes:
    """Naive control: K child processes of this script, each with its own session, synchronized by files."""

    def __init__(self, k, files, control):
        self.k, self.files, self.control = k, files, control
        self.n, self.procs, self.pass_info = 0, [], {}

    def __enter__(self):
        self.control.mkdir(parents=True)
        for rank in range(self.k):
            log = open(self.control / f'child-{rank}.log', 'w')
            self.procs.append(subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), '--control-worker', '--control-dir', str(self.control),
                 '--rank', str(rank), '--ranks', str(self.k), '--files', str(self.files)], stdout=log, stderr=log))
        self._wait([self.control / f'alive.{r}' for r in range(self.k)])
        return self

    def __exit__(self, *exc):
        (self.control / 'stop').write_text('')
        for p in self.procs:
            if exc[0] is not None:
                p.kill()  # parent failed: do not leave children holding the GPU
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()

    def _wait(self, paths):
        deadline = time.monotonic() + TIMEOUT_S
        while not all(p.exists() for p in paths):
            for rank, p in enumerate(self.procs):
                if p.poll() not in (None, 0):
                    tail = (self.control / f'child-{rank}.log').read_text(errors='replace')[-800:]
                    raise RuntimeError(f'Control worker {rank} exited {p.returncode}; log tail:\n{tail}')
            if time.monotonic() > deadline:
                raise TimeoutError('Control workers timed out')
            time.sleep(0.005)

    def run(self, indices, timeline=None):
        n = self.n
        self.n += 1
        self.pass_info = {}
        self._wait([self.control / f'ready.{r}.{n}' for r in range(self.k)])
        (self.control / f'go.{n}.tmp').write_text(json.dumps(indices))
        (self.control / f'go.{n}.tmp').rename(self.control / f'go.{n}')
        self._wait([self.control / f'done.{r}.{n}' for r in range(self.k)])
        starts, ends, images, latencies, memory = [], [], {}, [], []
        for rank in range(self.k):
            info = json.loads((self.control / f'done.{rank}.{n}').read_text())
            starts.append(info['start_ns'])
            ends.append(info['end_ns'])
            memory.append(info['cuda_mem_get_info'])
            pt = self.control / f'out.{rank}.{n}.pt'
            images.update(torch.load(pt, weights_only=True))
            pt.unlink()
            for i, s, e in info['items']:
                latencies.append((e - s) / 1e6)
                if timeline is not None:
                    timeline.append(('decode', i, s, e, rank))
        self.pass_info = {'cuda_mem_get_info': memory}  # per rank: free/total bytes before and after the pass
        return (max(ends) - min(starts)) / 1e6, images, latencies


def control_worker(args):
    """Child of Processes: load a session, then decode this rank's share of each go file's index list."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    control = Path(args.control_dir)
    blobs = [p.read_bytes() for p in sorted(Path(args.files).glob('*.hpcm'))]
    session = ResearchHpcmSession(CHECKPOINT)
    (control / f'alive.{args.rank}').write_text('')
    n = 0
    with torch.inference_mode():
        while True:
            (control / f'ready.{args.rank}.{n}').write_text('')
            go = control / f'go.{n}'
            while not go.exists():
                if (control / 'stop').exists():
                    return
                time.sleep(0.002)
            mine = json.loads(go.read_text())[args.rank::args.ranks]
            images, items = {}, []
            before = torch.cuda.mem_get_info()
            _sync()
            start = now()
            for i in mine:
                s = now()
                try:
                    images[i] = session.decode(blobs[i]).image
                except Exception as exc:  # e.g. OOM: the parent records it with its image id
                    images[i] = f'{type(exc).__name__}: {exc}'
                _sync()
                items.append((i, s, now()))
            end = now()
            memory = {'before': before, 'after': torch.cuda.mem_get_info()}
            torch.save({i: t if isinstance(t, str) else t.cpu() for i, t in images.items()},
                       control / f'out.{args.rank}.{n}.pt')
            (control / f'done.{args.rank}.{n}.tmp').write_text(json.dumps(
                {'start_ns': start, 'end_ns': end, 'items': items, 'cuda_mem_get_info': memory}))
            (control / f'done.{args.rank}.{n}.tmp').rename(control / f'done.{args.rank}.{n}')
            n += 1


class VariantFailed(Exception):
    """One pass gave wrong or failed images; `records` names each image."""

    def __init__(self, records):
        super().__init__(f'{len(records)} image(s) failed: {records}')
        self.records = records


def first_difference(actual, expected):
    """None if torch.equal; else the first differing element (c, y, x), both values, max abs diff and count."""
    if torch.equal(actual, expected):
        return None
    if actual.shape != expected.shape:
        return {'shape': list(actual.shape), 'reference_shape': list(expected.shape)}
    differ = actual != expected
    first = tuple(differ.nonzero()[0].tolist())
    return {'cyx': list(first[-3:]), 'reference': expected[first].item(), 'actual': actual[first].item(),
            'max_abs_diff': (actual.double() - expected.double()).abs().max().item(),
            'differing_elements': int(differ.sum())}


def stats(samples, latencies):
    tp = [s['throughput_img_s'] for s in samples]
    return {'throughput_img_s': statistics.median(tp), 'throughput_range': [min(tp), max(tp)],
            'latency_p50_ms': float(np.percentile(latencies, 50)), 'latency_p90_ms': float(np.percentile(latencies, 90)),
            'samples': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rounds', type=int, default=None,
                        help='default: number of timed variants (full cyclic Latin square of orders)')
    parser.add_argument('--variants', help='comma-separated subset of the timed variants (needs --development)')
    parser.add_argument('--development', action='store_true',
                        help='allow a variant subset or --rounds that is not a multiple of the variant count')
    parser.add_argument('--control-worker', action='store_true')
    parser.add_argument('--control-dir')
    parser.add_argument('--rank', type=int)
    parser.add_argument('--ranks', type=int)
    parser.add_argument('--files')
    args = parser.parse_args()
    if args.control_worker:
        return control_worker(args)
    if args.output is None:
        parser.error('--output is required')
    chosen = VARIANTS if args.variants is None else args.variants.split(',')
    if set(chosen) - set(VARIANTS):
        parser.error(f'unknown variants {sorted(set(chosen) - set(VARIANTS))}; choose from {VARIANTS}')
    requested = [v for v in VARIANTS if v in chosen]
    if requested != VARIANTS and not args.development:
        parser.error('a variant subset requires --development')
    if args.rounds is not None and (args.rounds < 1 or args.rounds % len(requested) and not args.development):
        parser.error(f'--rounds must be a positive multiple of {len(requested)} variants unless --development')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    record = {'stage': 'setup'}
    try:
        failures = evaluate(args, output, requested, record)
    except BaseException as error:  # the failed run keeps its directory with what was recorded
        (output / 'FAILED.json').write_text(json.dumps(
            {'exception': f'{type(error).__name__}: {error}', **record}, indent=2, default=str) + '\n')
        raise
    if failures:
        raise SystemExit(f'{len(failures)} failure record(s); {output / "report.json"} has complete=false')


def evaluate(args, output, requested, record):
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest_path = ROOT / MANIFEST
    items = json.loads(manifest_path.read_text())['images']  # always the full manifest
    sources = [Path(__file__)] + [p for d in ('hpcm_parallel', 'hpcm_research', 'hpcm_codec', 'hpcm_bench')
                                  for p in sorted((ROOT / d).glob('*.py'))] + [REGISTRY, manifest_path]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}
    git = lambda *c: subprocess.check_output(['git', '-C', str(ROOT), *c], text=True).strip()
    metadata = {'scope': f'one process; full kodak manifest ({len(items)} images); {CHECKPOINT}; not a repeated result by itself',
                'baseline': 'serial-session (native-overlap, one image at a time)',
                'checkpoint': CHECKPOINT, 'source_sha256': hashes, 'source_revision': git('rev-parse', 'HEAD'),
                'uncommitted_changes': git('status', '--porcelain').splitlines(), 'started': session_state(),
                'timing': {'variants': requested, 'variant_subset': requested != VARIANTS,
                           'development_flag': args.development, 'warmup_passes': WARMUP_PASSES,
                           'rounds': 'set after audit', 'passes_per_variant_per_round': PASSES,
                           'order': 'cyclic shift by round; rounds a multiple of the variant count give a Latin square',
                           'throughput': 'images / wall span of one pass over a split; CUDA synchronized; validation after the timer',
                           'speedup_vs_baseline': 'variant median throughput / serial-session median throughput, same split, '
                                                  'this process; absent for variants that are not exact',
                           'controls': 'upstream-serial (unpack + model.decompress + crop, no native or overlap patch; every '
                                       'blob passed the bounded native preflight in the audit) and native-serial are '
                                       'references, never the denominator',
                           'process_control': 'per-visit child processes, each with warmup passes; static round-robin share; '
                                              'span = min child start to max child end (CLOCK_MONOTONIC); each child records '
                                              'torch.cuda.mem_get_info() (free, total bytes) before and after every pass',
                           'latency': {
                               'serial-session, upstream-serial, native-serial': 'per image: decode start to image ready (CUDA synchronized), one image at a time',
                               'engine-1, threads-K': 'per image: worker job start to its stream synchronized (ParallelDecoder start_ns/end_ns); queue wait excluded',
                               'lockstep-K': 'per image: the chunk service time (decode_batch start to synchronized end), shared by the chunk items; queue wait excluded',
                               'processes-K': 'per image inside its child: decode start to image ready (CUDA synchronized); queue wait excluded'},
                           'failures': 'a mismatch or raised error in warm-up, timing or timeline records the variant, phase, '
                                       'round, pass and image id (mismatching tensor in mismatches/), drops the variant from '
                                       'later rounds, sets complete=false and exits nonzero'}}
    splits = {name: [n for n, it in enumerate(items) if it['split'] == name] for name in ('development', 'reporting')}
    allidx = list(range(len(items)))
    failures, orders, samples, where, dropped = [], [], {}, {}, set()
    lockstep_audit, control_audit, invalid = {}, {}, set()
    record.update(failures=failures, orders=orders, raw_samples=samples, lockstep_audit=lockstep_audit,
                  control_audit=control_audit, where=where)

    with torch.inference_mode():
        session = ResearchHpcmSession(CHECKPOINT)
        files = output / 'files'
        files.mkdir()
        blobs = []
        for n, item in enumerate(items):
            record.update(stage='encode', image=item['id'])
            path = ROOT / item['path']
            if sha256_file(path) != item['sha256']:
                raise RuntimeError(f'Photograph hash differs from manifest: {path}')
            saved = files / f'{n:03d}.hpcm'
            session.encode_file(path, saved)
            blobs.append(saved.read_bytes())
        record['stage'] = 'reference decode'
        reference_results = []
        for i, blob in enumerate(blobs):
            record['image'] = items[i]['id']
            reference_results.append(session.decode(blob, audit=True))
        reference = [r.image.cpu() for r in reference_results]
        evidence = [r.evidence for r in reference_results]

        # Controls: every blob passes the bounded native preflight (upstream) and both match the reference exactly.
        for name, backend in (('upstream-serial', 'upstream'), ('native-serial', 'native-serial')):
            if name in requested:
                record['stage'] = f'{name} audit'
                for i, blob in enumerate(blobs):
                    record['image'] = items[i]['id']
                    assert_evidence(evidence[i], session.decode(blob, backend=backend, audit=True).evidence)
                control_audit[name] = {'exact': True, 'images': [item['id'] for item in items]}
        record.pop('image')

        # Exact audit of lock-step batching before any timing; invalid variants are recorded, not timed.
        from hpcm_parallel.scheduler import decode_lockstep
        for k in (2, 4):
            if f'lockstep-{k}' not in requested:
                continue
            record['stage'] = f'lockstep-{k} audit'
            lockstep_audit[str(k)] = {'exact': True, 'first_difference': None}
            for i, r in enumerate(decode_lockstep(session, blobs, k, audit=True)):
                try:
                    if r['error'] is not None:
                        raise RuntimeError(r['error'])
                    assert_evidence(evidence[i], r['evidence'])
                except Exception as error:  # noqa: BLE001 - any divergence invalidates the variant
                    lockstep_audit[str(k)] = {'exact': False, 'first_difference': {
                        'image': items[i]['id'], 'error': f'{type(error).__name__}: {error}',
                        'pixels': None if r['image'] is None else first_difference(r['image'].cpu(), reference[i])}}
                    invalid.add(f'lockstep-{k}')
                    break
        names = [v for v in requested if v not in invalid]
        rounds = len(names) if args.rounds is None else args.rounds
        if not names or (rounds % len(names) and not args.development):
            raise RuntimeError(f'--rounds {rounds} cannot balance the {len(names)} variants left after the lock-step '
                               f'audit (invalid: {sorted(invalid)}); rerun with matching --rounds or --development')
        metadata['timing']['rounds'] = rounds
        metadata['timing']['balanced_order'] = rounds % len(names) == 0
        record['stage'] = 'timing'

        def make(name):
            kind, _, k = name.partition('-')
            if name == 'serial-session':
                return contextlib.nullcontext(Serial(lambda b: session.decode(b).image, blobs))
            if name == 'native-serial':
                return contextlib.nullcontext(Serial(lambda b: session.decode(b, backend='native-serial').image, blobs))
            if name == 'upstream-serial':
                return contextlib.nullcontext(Serial(lambda b: upstream_decode(session, b), blobs))
            if kind in ('engine', 'threads'):
                return Engine(session, blobs, workers=int(k))
            if kind == 'lockstep':
                return Engine(session, blobs, batch=int(k))
            raise ValueError(name)

        samples.update({v: {s: [] for s in splits} for v in names})
        lat = {v: {s: [] for s in splits} for v in names}
        timelines, inproc = {}, {}
        mismatches = output / 'mismatches'

        def one_pass(runner, name, indices, phase, rnd=None, p=0, timeline=None):
            where.clear()
            where.update({'variant': name, 'phase': phase, 'round': rnd, 'pass': p})
            wall, images, latencies = runner.run(indices, timeline)
            where.update(getattr(runner, 'pass_info', {}))
            bad = []
            for i, image in images.items():  # validation after the timer
                if isinstance(image, str):  # the job's own error
                    kind, _, message = image.partition(': ')
                    bad.append({'image': items[i]['id'], 'error_type': kind, 'message': message})
                elif (diff := first_difference(image.cpu(), reference[i])) is not None:
                    mismatches.mkdir(exist_ok=True)
                    path = mismatches / f'{name}-{items[i]["id"]}-r{phase if rnd is None else rnd}-p{p}.pt'
                    with open(path, 'xb') as handle:
                        torch.save(image.cpu(), handle)
                    bad.append({'image': items[i]['id'], 'first_difference': diff, 'tensor': str(path.relative_to(output))})
            if bad:
                raise VariantFailed(bad)
            return wall, latencies

        def measure(runner, name, rnd):
            for split, idx in splits.items():
                for p in range(PASSES):
                    wall, latencies = one_pass(runner, name, idx, split, rnd, p)
                    samples[name][split].append({'round': rnd, 'pass': p, 'span_ms': wall,
                                                 'throughput_img_s': len(idx) / (wall / 1e3),
                                                 **getattr(runner, 'pass_info', {})})
                    lat[name][split] += latencies

        def guarded(name, rnd, action, *action_args):
            """A mismatch or raised error is recorded and drops the variant; the others continue."""
            where.clear()
            where.update({'variant': name, 'phase': 'setup', 'round': rnd})
            try:
                action(*action_args)
            except Exception as error:  # noqa: BLE001 - includes torch.cuda.OutOfMemoryError
                found = error.records if isinstance(error, VariantFailed) else [
                    {'error_type': type(error).__name__, 'message': str(error)}]
                failures.extend({**where, **r} for r in found)
                dropped.add(name)
                print(f'FAILED {name}: {[{**where, **r} for r in found]}', flush=True)

        def warm(name):
            inproc[name] = stack.enter_context(make(name))
            for p in range(WARMUP_PASSES):
                one_pass(inproc[name], name, allidx, 'warmup', p=p)

        def visit(name, rnd):
            if name in inproc:
                return measure(inproc[name], name, rnd)
            k = int(name.partition('-')[2])
            torch.cuda.empty_cache()  # children need the GPU memory the parent's allocator cache holds
            with Processes(k, files, output / 'control' / f'{name}-round{rnd}') as runner:
                for p in range(WARMUP_PASSES):
                    one_pass(runner, name, allidx, 'warmup', rnd, p)
                measure(runner, name, rnd)
                if name not in timelines:  # one extra untimed pass per variant
                    tl = []
                    one_pass(runner, name, allidx, 'timeline', rnd, timeline=tl)
                    timelines[name] = tl

        def timeline_pass(name):
            tl = []
            one_pass(inproc[name], name, allidx, 'timeline', timeline=tl)
            timelines[name] = tl

        with contextlib.ExitStack() as stack:
            for name in names:
                if not name.startswith('processes'):
                    guarded(name, None, warm, name)
            for rnd in range(rounds):
                rotation = names[rnd % len(names):] + names[:rnd % len(names)]
                orders.append([n for n in rotation if n not in dropped])
                for name in orders[-1]:
                    guarded(name, rnd, visit, name, rnd)
            for name in list(inproc):
                if name not in dropped:
                    guarded(name, None, timeline_pass, name)

        record['stage'] = 'final guards'
        if sha256_file(session.paths.checkpoint) != session.checkpoint_sha256:
            raise RuntimeError('Checkpoint changed during evaluation')

    phases = {}
    for name, tl in timelines.items():
        total = {}
        for phase, _, s, e, _ in tl:
            total[phase] = total.get(phase, 0) + (e - s) / 1e6 / len(items)
        phases[name] = total
    variants = {}
    for name in names:
        variants[name] = {'exact': name not in dropped,
                          **{s: stats(samples[name][s], lat[name][s]) for s in splits if samples[name][s]}}
        if name in dropped:
            variants[name]['failures'] = [f for f in failures if f['variant'] == name]
    baseline = variants.get('serial-session', {})
    if baseline.get('exact'):
        for entry in variants.values():
            if entry['exact']:
                for s in splits:
                    entry[s]['speedup_vs_baseline'] = entry[s]['throughput_img_s'] / baseline[s]['throughput_img_s']
    for name in invalid:
        variants[name] = {'exact': False, 'invalid': 'lock-step audit not exact; not timed'}
    verify_working()
    if any(sha256_file(ROOT / n) != v for n, v in hashes.items()):
        raise RuntimeError('Source, registry or manifest changed during evaluation')
    report = {**metadata, 'checkpoint_sha256': session.checkpoint_sha256,
              'identity': comparison_identity(torch), 'splits': {s: [items[i]['id'] for i in idx] for s, idx in splits.items()},
              'complete': not failures, 'failures': failures, 'orders': orders,
              'variants': variants, 'lockstep_audit': lockstep_audit, 'control_audit': control_audit,
              'timeline': {n: [list(t) for t in tl] for n, tl in timelines.items()},
              'phase_breakdown_ms': phases, 'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, v in variants.items():
        print(name, 'exact' if v['exact'] else 'NOT EXACT',
              {s: (round(v[s]['throughput_img_s'], 2), round(v[s].get('speedup_vs_baseline', float('nan')), 3),
                   round(v[s]['latency_p50_ms'], 1), round(v[s]['latency_p90_ms'], 1)) for s in splits if s in v}, flush=True)
    return failures


if __name__ == '__main__':
    main()
