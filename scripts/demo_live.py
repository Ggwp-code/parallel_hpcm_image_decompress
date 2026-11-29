"""One command for the live demo: opens a browser page; each pick or race is a real GPU measurement.

--replay DIR serves a saved session with no GPU; --export DIR --out FILE writes one offline HTML file.
"""
import argparse
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpcm_demo.recording import export_html, new_session_dir
from hpcm_demo.server import DATASETS, PAGE_DIR, DemoState, GpuBusy, evidence_paths, gpu_lock, load_evidence, make_server

LOCK = ROOT / '.superpowers' / 'gpu.lock'
EVIDENCE = ['results/parallel-decoding-aggregate-20261127.json', 'results/tiled-decoding-aggregate-20261127.json']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replay', type=Path, metavar='DIR', help='serve a saved session, no GPU')
    ap.add_argument('--export', type=Path, metavar='DIR', help='export a saved session as one HTML file and exit')
    ap.add_argument('--out', type=Path, help='output file for --export')
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--evidence', nargs='*', default=None, metavar='FILE',
                    help='aggregate JSON files for benchmark reference markers (default: the 20261127 aggregates, which may be missing; typed files must exist)')
    args = ap.parse_args()
    if bool(args.export) != bool(args.out):
        ap.error('--export and --out go together')
    if args.export and args.replay:
        ap.error('--export and --replay are exclusive')
    for d in (args.replay, args.export):
        if d and not d.is_dir():
            ap.error(f'not a directory: {d}')
    try:
        evidence = load_evidence(evidence_paths(args.evidence, EVIDENCE, ROOT))
    except ValueError as e:
        sys.exit(str(e))

    if args.export:
        print(export_html(args.export, evidence, PAGE_DIR, args.out))
        return
    if args.replay:
        state = DemoState(args.replay, None, evidence, LOCK)
    else:
        from hpcm_demo import ladder, photos, reference
        from hpcm_parallel.scheduler import ParallelDecoder
        from hpcm_research.session import ResearchHpcmSession
        try:
            with gpu_lock(LOCK):  # all GPU work, including the CUDA context, happens under the lock
                session_dir = new_session_dir(ROOT / 'results')
                session = ResearchHpcmSession(ladder.CHECKPOINT)
                decoders = {w: ParallelDecoder(session, w) for w in (1, 2, 3, 4)}
                ladder.prepare_kodak(session, session_dir / 'files', lambda *a: print('prepare', *a, flush=True))
        except GpuBusy:
            sys.exit(f'GPU is busy ({LOCK} is held); use --replay DIR instead.')
        for dataset in DATASETS:
            for item in photos.catalog(dataset):
                photos.thumbnail(item, session_dir / 'thumbs' / dataset)
        files, prepared = session_dir / 'files', {}

        def prep(p, progress):
            key = (p['dataset'], p['stem'])
            if key not in prepared:  # one photo kept: its original tensor is large
                prepared.clear()
                prepared[key] = ladder.prepare_photo(session, p['dataset'], p['stem'], files, progress)
            return prepared[key]

        def race(p, progress, emit):
            power_before = ladder.gpu_power()
            prep_ = prep(p, progress)
            ticks = reference.photo_ticks(p['dataset'], prep_['item']['path'], ROOT / 'results')
            data, out = ladder.race(session, decoders, prep_, p['rungs'], ticks, progress, emit)
            return 'race', data, out, ladder.meta(session, power_before)

        def kodak(p, progress, emit):
            power_before = ladder.gpu_power()
            data, out = ladder.kodak(session, decoders, files, p['workers'], reference.kodak_ticks(evidence['kodak']),
                                     progress, emit)
            return 'kodak', data, out, ladder.meta(session, power_before)

        state = DemoState(session_dir, {'prepare': lambda p, pr, em: prep(p, pr) and None, 'race': race, 'kodak': kodak},
                          evidence, LOCK)
    with make_server(state, args.port) as srv:
        url = f'http://127.0.0.1:{srv.server_address[1]}/'
        print(f'demo at {url}  (session {state.session_dir})', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
