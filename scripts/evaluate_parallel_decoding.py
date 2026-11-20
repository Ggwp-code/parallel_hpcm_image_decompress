"""Part 1 throughput evaluation: multi-image parallel HPCM decoding on the full Kodak manifest.

Real encode of all 24 photographs, saved files, reread, exact reference decode (native-overlap, audit=True),
then same-session rotating throughput passes of: serial-session (the baseline), engine-1, threads-K,
lockstep-K and the naive multi-process control processes-K. Every timed output is compared with torch.equal
against the reference AFTER its timer. Development (IDs 1-6) and reporting splits are separate passes.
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

from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence
from hpcm_research.session import REGISTRY, ResearchHpcmSession

CHECKPOINT = 'hpcm-base-mse-0.0067'
MANIFEST = 'docs/kodak-manifest.json'
WARMUP_PASSES, PASSES = 2, 3
VARIANTS = ['serial-session', 'engine-1', 'threads-2', 'threads-3', 'threads-4', 'lockstep-2', 'lockstep-4',
            'processes-2', 'processes-4']
TIMEOUT_S = 600


def now():
    return time.monotonic_ns()


def _sync():
    torch.cuda.synchronize()


class Serial:
    """The baseline: session.decode one image at a time."""

    def __init__(self, session, blobs):
        self.session, self.blobs = session, blobs

    def run(self, indices, timeline=None):
        images, latencies = {}, []
        _sync()
        begin = now()
        for i in indices:
            start = now()
            images[i] = self.session.decode(self.blobs[i]).image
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
        for r in results:
            if r.get('error') is not None:
                raise RuntimeError(f'Decode job failed: {r["error"]!r}')
        if timeline is not None:
            for phase, item, start, end in sub:
                worker = results[item].get('worker') if isinstance(item, int) and 0 <= item < len(results) else None
                timeline.append((phase, indices[item] if isinstance(item, int) and 0 <= item < len(indices) else item,
                                 start, end, worker))
        latencies = [(r['end_ns'] - r['start_ns']) / 1e6 if 'start_ns' in r else wall for r in results]
        return wall, {i: r['image'] for i, r in zip(indices, results)}, latencies


class Processes:
    """Naive control: K child processes of this script, each with its own session, synchronized by files."""

    def __init__(self, k, files, control):
        self.k, self.files, self.control = k, files, control
        self.n, self.procs = 0, []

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
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()

    def _wait(self, paths):
        deadline = time.monotonic() + TIMEOUT_S
        while not all(p.exists() for p in paths):
            if any(p.poll() not in (None, 0) for p in self.procs):
                raise RuntimeError(f'A control worker died; see {self.control}/child-*.log')
            if time.monotonic() > deadline:
                raise TimeoutError('Control workers timed out')
            time.sleep(0.005)

    def run(self, indices, timeline=None):
        n = self.n
        self.n += 1
        self._wait([self.control / f'ready.{r}.{n}' for r in range(self.k)])
        (self.control / f'go.{n}.tmp').write_text(json.dumps(indices))
        (self.control / f'go.{n}.tmp').rename(self.control / f'go.{n}')
        self._wait([self.control / f'done.{r}.{n}' for r in range(self.k)])
        starts, ends, images, latencies = [], [], {}, []
        for rank in range(self.k):
            info = json.loads((self.control / f'done.{rank}.{n}').read_text())
            starts.append(info['start_ns'])
            ends.append(info['end_ns'])
            pt = self.control / f'out.{rank}.{n}.pt'
            images.update(torch.load(pt, weights_only=True))
            pt.unlink()
            for i, s, e in info['items']:
                latencies.append((e - s) / 1e6)
                if timeline is not None:
                    timeline.append(('decode', i, s, e, rank))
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
            _sync()
            start = now()
            for i in mine:
                s = now()
                images[i] = session.decode(blobs[i]).image
                _sync()
                items.append((i, s, now()))
            end = now()
            torch.save({i: t.cpu() for i, t in images.items()}, control / f'out.{args.rank}.{n}.pt')
            (control / f'done.{args.rank}.{n}.tmp').write_text(json.dumps({'start_ns': start, 'end_ns': end, 'items': items}))
            (control / f'done.{args.rank}.{n}.tmp').rename(control / f'done.{args.rank}.{n}')
            n += 1


def check(images, reference, label):
    """Exact comparison with the audited reference, outside any timer."""
    for i, image in images.items():
        if not torch.equal(image.cpu(), reference[i]):
            raise AssertionError(f'Timed decode changed reconstruction: {label} image {i}, '
                                 f'max abs diff {(image.cpu() - reference[i]).abs().max().item()}')


def stats(samples, latencies):
    tp = [s['throughput_img_s'] for s in samples]
    return {'throughput_img_s': statistics.median(tp), 'throughput_range': [min(tp), max(tp)],
            'latency_p50_ms': float(np.percentile(latencies, 50)), 'latency_p90_ms': float(np.percentile(latencies, 90)),
            'samples': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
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
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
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
                'checkpoint': CHECKPOINT, 'source_sha256': hashes, 'source_revision': git('rev-parse', 'HEAD'),
                'uncommitted_changes': git('status', '--porcelain').splitlines(), 'started': session_state(),
                'timing': {'variants': VARIANTS, 'warmup_passes': WARMUP_PASSES, 'rounds': args.rounds,
                           'passes_per_variant_per_round': PASSES, 'order': 'rotating by round',
                           'throughput': 'images / wall span of one pass over a split; CUDA synchronized; validation after the timer',
                           'process_control': 'per-visit child processes, each with warmup passes; static round-robin share; '
                                              'span = min child start to max child end (CLOCK_MONOTONIC)',
                           'latency': 'per-image decode time inside the pass (lockstep: batch wall if no per-job time)'}}
    splits = {name: [n for n, it in enumerate(items) if it['split'] == name] for name in ('development', 'reporting')}
    allidx = list(range(len(items)))

    with torch.inference_mode():
        session = ResearchHpcmSession(CHECKPOINT)
        files = output / 'files'
        files.mkdir()
        blobs = []
        for n, item in enumerate(items):
            path = ROOT / item['path']
            if sha256_file(path) != item['sha256']:
                raise RuntimeError(f'Photograph hash differs from manifest: {path}')
            saved = files / f'{n:03d}.hpcm'
            session.encode_file(path, saved)
            blobs.append(saved.read_bytes())
        reference_results = [session.decode(b, audit=True) for b in blobs]
        reference = [r.image.cpu() for r in reference_results]
        evidence = [r.evidence for r in reference_results]

        # Exact audit of lock-step batching before any timing; invalid variants are recorded, not timed.
        from hpcm_parallel.scheduler import decode_lockstep
        lockstep_audit, invalid = {}, set()
        for k in (2, 4):
            lockstep_audit[str(k)] = {'exact': True, 'first_difference': None}
            try:
                for i, r in enumerate(decode_lockstep(session, blobs, k, audit=True)):
                    assert_evidence(evidence[i], r['evidence'])
                    check({i: r['image']}, reference, f'lockstep-{k}')
            except Exception as error:  # noqa: BLE001 - any divergence invalidates the variant
                lockstep_audit[str(k)] = {'exact': False, 'first_difference': repr(error)}
                invalid.add(f'lockstep-{k}')
        names = [v for v in VARIANTS if v not in invalid]

        def make(name):
            kind, _, k = name.partition('-')
            if name == 'serial-session':
                return contextlib.nullcontext(Serial(session, blobs))
            if kind in ('engine', 'threads'):
                return Engine(session, blobs, workers=int(k))
            if kind == 'lockstep':
                return Engine(session, blobs, batch=int(k))
            raise ValueError(name)

        samples = {v: {s: [] for s in splits} for v in names}
        lat = {v: {s: [] for s in splits} for v in names}
        timelines = {}

        def one_pass(runner, name, indices, label, timed=True, timeline=None):
            wall, images, latencies = runner.run(indices, timeline)
            check(images, reference, name)
            return wall, latencies

        def measure(runner, name, rnd):
            for split, idx in splits.items():
                for p in range(PASSES):
                    wall, latencies = one_pass(runner, name, idx, split)
                    samples[name][split].append({'round': rnd, 'pass': p, 'span_ms': wall,
                                                 'throughput_img_s': len(idx) / (wall / 1e3)})
                    lat[name][split] += latencies

        with contextlib.ExitStack() as stack:
            inproc = {}
            for name in names:
                if not name.startswith('processes'):
                    inproc[name] = stack.enter_context(make(name))
                    for _ in range(WARMUP_PASSES):
                        one_pass(inproc[name], name, allidx, 'warmup')
            for rnd in range(args.rounds):
                order = names[rnd % len(names):] + names[:rnd % len(names)]
                for name in order:
                    if name in inproc:
                        measure(inproc[name], name, rnd)
                        continue
                    k = int(name.partition('-')[2])
                    torch.cuda.empty_cache()  # children need the GPU memory the parent's allocator cache holds
                    with Processes(k, files, output / 'control' / f'{name}-round{rnd}') as runner:
                        for _ in range(WARMUP_PASSES):
                            one_pass(runner, name, allidx, 'warmup')
                        measure(runner, name, rnd)
                        if name not in timelines:  # one extra untimed pass per variant
                            tl = []
                            one_pass(runner, name, allidx, 'timeline', timeline=tl)
                            timelines[name] = tl
            for name, runner in inproc.items():
                tl = []
                one_pass(runner, name, allidx, 'timeline', timeline=tl)
                timelines[name] = tl

        if sha256_file(session.paths.checkpoint) != session.checkpoint_sha256:
            raise RuntimeError('Checkpoint changed during evaluation')

    phases = {}
    for name, tl in timelines.items():
        total = {}
        for phase, _, s, e, _ in tl:
            total[phase] = total.get(phase, 0) + (e - s) / 1e6 / len(items)
        phases[name] = total
    variants = {name: {s: stats(samples[name][s], lat[name][s]) for s in splits} for name in names}
    for name in invalid:
        variants[name] = {'invalid': 'lock-step audit not exact; not timed'}
    verify_working()
    if any(sha256_file(ROOT / n) != v for n, v in hashes.items()):
        raise RuntimeError('Source, registry or manifest changed during evaluation')
    report = {**metadata, 'checkpoint_sha256': session.checkpoint_sha256,
              'identity': comparison_identity(torch), 'splits': {s: [items[i]['id'] for i in idx] for s, idx in splits.items()},
              'variants': variants, 'lockstep_audit': lockstep_audit,
              'timeline': {n: [list(t) for t in tl] for n, tl in timelines.items()},
              'phase_breakdown_ms': phases, 'finished': session_state(), 'final_guards_passed': True}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, v in variants.items():
        if 'invalid' not in v:
            print(name, {s: (round(d['throughput_img_s'], 2), round(d['latency_p50_ms'], 1), round(d['latency_p90_ms'], 1))
                         for s, d in v.items()}, flush=True)


if __name__ == '__main__':
    main()
