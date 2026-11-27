"""One command for the live demo: opens a browser page; each Run click is a real GPU measurement.

--replay DIR serves a saved session with no GPU; --export DIR --out FILE writes one offline HTML file.
"""
import argparse
import json
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hpcm_demo.recording import export_html, new_session_dir
from hpcm_demo.server import PAGE_DIR, DemoState, GpuBusy, gpu_lock, make_server

LOCK = ROOT / '.superpowers' / 'gpu.lock'
EVIDENCE = ['results/parallel-decoding-aggregate-20261127.json', 'results/tiled-decoding-aggregate-20261127.json']


def load_evidence(files):
    out = {}
    for f in files:
        p = Path(f) if Path(f).is_absolute() else ROOT / f
        out[p.name] = json.loads(p.read_text()) if p.is_file() else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replay', type=Path, metavar='DIR', help='serve a saved session, no GPU')
    ap.add_argument('--export', type=Path, metavar='DIR', help='export a saved session as one HTML file and exit')
    ap.add_argument('--out', type=Path, help='output file for --export')
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--evidence', nargs='*', default=EVIDENCE, metavar='FILE',
                    help='aggregate JSON files shown in act 3 (missing files show as not available)')
    args = ap.parse_args()
    if bool(args.export) != bool(args.out):
        ap.error('--export and --out go together')
    if args.export and args.replay:
        ap.error('--export and --replay are exclusive')
    evidence = load_evidence(args.evidence)

    if args.export:
        print(export_html(args.export, evidence, PAGE_DIR, args.out))
        return
    if args.replay:
        state = DemoState(args.replay, None, evidence, LOCK)
    else:
        from hpcm_demo import measure
        from hpcm_parallel.scheduler import ParallelDecoder
        from hpcm_research.session import ResearchHpcmSession
        session_dir = new_session_dir(ROOT / 'results')
        session = ResearchHpcmSession(measure.CHECKPOINT)
        decoder = ParallelDecoder(session, measure.WORKERS)
        try:
            with gpu_lock(LOCK):
                data = measure.prepare(session, decoder, session_dir / 'files')
        except GpuBusy:
            sys.exit(f'GPU is busy ({LOCK} is held); use --replay DIR instead.')
        runners = {
            'race': lambda: (*measure.measure_race(session, decoder, data['kodak']), measure.meta(session)),
            'tiles': lambda: (*measure.measure_tiles(session, decoder, data['clic']), measure.meta(session)),
        }
        state = DemoState(session_dir, runners, evidence, LOCK)
    srv = make_server(state, args.port)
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
