"""One-command demo: serial vs 4-worker HPCM decoding race, tile mosaic, HTML results page.

Live numbers are one run in this process; repeated-measurement evidence is shown only
from --evidence aggregate JSON files and is labelled separately. Needs CUDA + native coder.

Superseded by scripts/demo_live.py and kept because docs/parallel-decoding-evidence.md cites its seam and PSNR output.
"""

import argparse
import html
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PHASE_COLORS = {'hyper': '#8c6bb1', 'prior': '#3182bd', 'rans': '#e6550d', 'synthesis': '#31a354'}
WORKERS, TILE = 4, 512


def svg_timeline(serial, parallel, phases):
    """serial: [(start_ns, end_ns)]; parallel: {worker: [(start,end)]}; phases: [(phase, worker, s, e)]. Shared time axis."""
    t0s = min(s for s, _ in serial)
    t0p = min(s for v in parallel.values() for s, _ in v)
    span = max(max(e for _, e in serial) - t0s, max(e for v in parallel.values() for _, e in v) - t0p) / 1e9
    left, width, lane, gap = 90, 900, 22, 6
    scale = width / span
    lanes = [('serial', None)] + [(f'worker {w}', w) for w in sorted(parallel)]
    height = 40 + len(lanes) * (lane + gap) + 50
    out = [f'<svg viewBox="0 0 {left + width + 20} {height}" role="img" aria-label="Decode timeline, serial versus parallel workers" '
           f'xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:1010px;font:12px sans-serif">']
    for i, (name, w) in enumerate(lanes):
        y = 20 + i * (lane + gap)
        out.append(f'<text x="{left - 8}" y="{y + 15}" text-anchor="end" fill="currentColor">{name}</text>'
                   f'<rect x="{left}" y="{y}" width="{width}" height="{lane}" fill="none" stroke="#8884"/>')
        if w is None:
            for k, (s, e) in enumerate(serial):
                out.append(f'<rect x="{left + (s - t0s) / 1e9 * scale:.1f}" y="{y}" width="{max((e - s) / 1e9 * scale, .5):.1f}" '
                           f'height="{lane}" fill="{"#636363" if k % 2 else "#969696"}"><title>image {k}: {(e - s) / 1e6:.0f} ms</title></rect>')
        else:
            for s, e in parallel[w]:
                out.append(f'<rect x="{left + (s - t0p) / 1e9 * scale:.1f}" y="{y}" width="{max((e - s) / 1e9 * scale, .5):.1f}" '
                           f'height="{lane}" fill="#bdbdbd44"/>')
            for ph, pw, s, e in sorted(phases, key=lambda p: p[0] == 'rans'):  # rans last: it overlaps prior
                if pw == w:
                    out.append(f'<rect x="{left + (s - t0p) / 1e9 * scale:.1f}" y="{y + (12 if ph == "rans" else 4)}" width="{max((e - s) / 1e9 * scale, .3):.1f}" '
                               f'height="{(lane - 8) // 2 if ph == "rans" else lane - 8}" fill="{PHASE_COLORS.get(ph, "#999")}"><title>{ph} {(e - s) / 1e6:.1f} ms</title></rect>')
    base = 20 + len(lanes) * (lane + gap)
    ticks = 5
    for k in range(ticks + 1):
        x = left + width * k / ticks
        out.append(f'<text x="{x:.0f}" y="{base + 14}" text-anchor="middle" fill="currentColor">{span * k / ticks:.1f}s</text>')
    for k, (ph, c) in enumerate(PHASE_COLORS.items()):
        out.append(f'<rect x="{left + k * 110}" y="{base + 26}" width="12" height="12" fill="{c}"/>'
                   f'<text x="{left + k * 110 + 17}" y="{base + 37}" fill="currentColor">{ph}</text>')
    out.append('</svg>')
    return ''.join(out)


def _rng(r):
    return f"{r['median']:.4g} ({r['min']:.4g} to {r['max']:.4g})" if isinstance(r, dict) else '-'


def _table(head, rows):
    h = ''.join(f'<th>{html.escape(c)}</th>' for c in head)
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(c))}</td>' for c in r) + '</tr>' for r in rows)
    return f'<div class="scroll"><table><tr>{h}</tr>{body}</table></div>'


def evidence_section(paths):
    """Render the Task 7 aggregates (docs: aggregate-schema); values are median (min to max) across fresh processes."""
    if not paths:
        return ''
    parts = ['<h2>Repeated measurements</h2><p>Not from this run. Aggregates of repeated real-image measurements; '
             'each cell is median (min to max) across fresh processes.</p>']
    for p in paths:
        agg = json.loads(Path(p).read_text())
        parts.append(f'<h3>{html.escape(str(p))}</h3><p>{html.escape(agg.get("label", ""))}</p>')
        for split, d in agg.get('splits', {}).items():
            rows = [(n, _rng(v.get('throughput_img_s')) if 'failures' not in v else f'FAILED ({len(v["failures"])} records)', _rng(v.get('speedup_vs_serial')), _rng(v.get('latency_p50_ms')),
                     _rng(v.get('latency_p90_ms'))) for n, v in d['variants'].items()]
            parts.append(f'<h4>{html.escape(split)} split, {d["images"]} images</h4>' +
                         _table(['variant', 'img/s', 'speedup vs serial', 'p50 ms', 'p90 ms'], rows))
        if 'lockstep_exact' in agg:
            parts.append('<p>Lock-step exact: ' + html.escape(json.dumps(agg['lockstep_exact'])) + '</p>')
        for ds, d in agg.get('datasets', {}).items():
            note = ' (incomplete)' if d.get('incomplete') else ''
            for tile, t in d['tile_sizes'].items():
                rows = [(n, _rng(v.get('latency_ms')), _rng(v.get('speedup_vs_whole'))) for n, v in t['variants'].items()]
                bd = t.get('bd_rate_percent')
                bd = f'BD-rate {bd:.2f}%' if bd is not None else f'BD-rate undefined: {t.get("bd_rate_undefined")}'
                parts.append(f'<h4>{html.escape(ds)}{note}, {d["images"]} images, tile {tile}</h4><p>{html.escape(bd)}; '
                             'peak memory MiB: ' + html.escape('; '.join(f'{k} {_rng(v)}' for k, v in t.get('peak_memory_mib', {}).items())) + '</p>' +
                             _table(['variant', 'latency ms', 'speedup vs whole'], rows))
        if agg.get('failures'):
            parts.append(f'<p>Failures recorded: {len(agg["failures"])}</p>')
    return ''.join(parts)


def page(demo, svg, evidence):
    r, m = demo['race'], demo['mosaic']
    return f'''<!doctype html><meta charset="utf-8"><title>Parallel HPCM decoding demo</title>
<style>:root{{color-scheme:light dark}}body{{font:15px system-ui;max-width:1040px;margin:auto;padding:1rem 16px}}
img{{max-width:100%;image-rendering:pixelated}}.scroll{{overflow-x:auto}}th,td{{text-align:left;padding:2px 12px;border-bottom:1px solid #8883}}
.big{{font-size:1.6em;font-weight:600}}</style>
<h1>Parallel HPCM decoding</h1>
<h2>Live race (this run only, single measurement)</h2>
<p>24 Kodak photographs, saved compressed files, decoded by the same pretrained HPCM checkpoint.</p>
<p class="big">serial {r['serial_s']:.2f} s ({r['serial_ips']:.2f} img/s) vs {WORKERS} workers {r['parallel_s']:.2f} s
({r['parallel_ips']:.2f} img/s): {r['speedup']:.2f}x</p>
<p><b>Exactness:</b> {r['identical']}/{r['n']} identical to the serial decode (torch.equal).</p>
<h3>Timeline</h3>{svg}
<p>Top lane: serial decode, one bar per image. Lower lanes: each worker; coloured segments are pipeline phases
(GPU prior/synthesis in blue/green, hyper in purple; the CPU rANS bursts in orange are too short to see at this scale), grey is the job span.</p>
<h2>Tile mosaic (derived workload: one CLIC photograph, {m['hw'][0]}x{m['hw'][1]}, {TILE}px tiles)</h2>
<p>Whole-image decode {m['whole_s']:.2f} s; tiled decode with {WORKERS} workers {m['tiled_s']:.2f} s
({m['tiles']} tiles, single measurement). Tiling is a different bitstream: file {m['whole_bytes']} B whole vs
{m['tiled_bytes']} B tiled, PSNR vs original {m['whole_psnr']:.2f} dB whole / {m['tiled_psnr']:.2f} dB tiled.</p>
<p><img src="tiled_grid.png" alt="tiled decode with grid"></p>
<p>Seam close-up (4x, across the first tile boundary): whole-image decode | tiled decode</p>
<p><img src="seam.png" alt="seam close-up"></p>
{evidence}'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evidence', nargs='*', default=[])
    args = ap.parse_args()

    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    from hpcm_parallel.scheduler import ParallelDecoder
    from hpcm_parallel.tiles import encode_tiled, decode_tiled, tile_grid
    from hpcm_research.session import ResearchHpcmSession

    out = ROOT / 'results' / f'demo-{time.strftime("%Y%m%d-%H%M%S")}'
    out.mkdir(parents=True)
    session = ResearchHpcmSession('hpcm-base-mse-0.0067')
    kodak = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
    assert len(kodak) == 24
    files = []
    for e in kodak:
        dst = out / 'bitstreams' / (Path(e['path']).stem + '.hpcm')
        dst.parent.mkdir(exist_ok=True)
        session.encode_file(ROOT / e['path'], dst)
        files.append(dst)
    blobs = [f.read_bytes() for f in files]
    print(f'encoded {len(blobs)} photographs, {sum(map(len, blobs))} bytes', flush=True)

    decoder = ParallelDecoder(session, WORKERS)
    decoder.decode_all(blobs[:WORKERS])  # warm-up, untimed
    session.decode(blobs[0])

    serial, serial_t = [], []
    t_all = time.monotonic_ns()
    for i, b in enumerate(blobs):
        s = time.monotonic_ns()
        serial.append(session.decode(b).image.clone())
        torch.cuda.synchronize()
        serial_t.append((s, time.monotonic_ns()))
        print(f'  serial {i + 1}/24  {(time.monotonic_ns() - t_all) / 1e9:.1f}s', flush=True)
    serial_s = (time.monotonic_ns() - t_all) / 1e9

    timeline = []
    t0 = time.monotonic_ns()
    results = decoder.decode_all(blobs, timeline=timeline)
    torch.cuda.synchronize()
    parallel_s = (time.monotonic_ns() - t0) / 1e9
    errors = [r['error'] for r in results if r['error']]
    assert not errors, errors
    identical = sum(torch.equal(a, r['image']) for a, r in zip(serial, results))
    print(f'serial {serial_s:.2f}s ({24 / serial_s:.2f} img/s)  {WORKERS} workers {parallel_s:.2f}s '
          f'({24 / parallel_s:.2f} img/s)  speedup {serial_s / parallel_s:.2f}x', flush=True)
    print(f'exactness: {identical}/24 identical', flush=True)
    assert identical == 24

    by_worker = {}
    for r in results:
        by_worker.setdefault(r['worker'], []).append((r['start_ns'], r['end_ns']))
    phases = [(t[0], t[4] if len(t) > 4 else results[t[1]]['worker'], t[2], t[3]) for t in timeline]
    svg = svg_timeline(serial_t, by_worker, phases)

    # tile mosaic
    clic = json.loads((ROOT / 'docs/clic2020-native-manifest.json').read_text())['images'][0]
    src = ROOT / clic['path']
    rgb = np.asarray(Image.open(src).convert('RGB'))
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).cuda()
    whole_file = out / 'clic0.hpcm'
    session.encode_file(src, whole_file)
    session.decode(whole_file.read_bytes())  # warm-up
    s = time.monotonic_ns()
    whole = session.decode(whole_file.read_bytes()).image
    torch.cuda.synchronize()
    whole_s = (time.monotonic_ns() - s) / 1e9
    tiled_blob = encode_tiled(session, x, TILE)
    (out / 'clic0.hpcmt').write_bytes(tiled_blob)
    s = time.monotonic_ns()
    tiled = decode_tiled(decoder, tiled_blob)
    torch.cuda.synchronize()
    tiled_s = (time.monotonic_ns() - s) / 1e9
    timg = tiled['image']
    print(f'mosaic: whole {whole_s:.2f}s, tiled/{WORKERS} workers {tiled_s:.2f}s', flush=True)

    def png(t):
        return Image.fromarray((t[0].clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0).cpu().numpy())

    def psnr(t):
        return float(10 * torch.log10(1 / ((t.float() - x) ** 2).mean()))
    H, W = x.shape[-2:]
    pw, pt = png(whole), png(timg)
    pw.save(out / 'whole.png')
    pt.save(out / 'tiled.png')
    grid = pt.copy()
    d = ImageDraw.Draw(grid)
    for top, left, _, _ in tile_grid(H, W, TILE):
        d.rectangle([left, top, W - 1, H - 1], outline=(255, 255, 0), width=3)
    grid.save(out / 'tiled_grid.png')
    cx, cy, r = TILE, min(TILE, H // 2), 48
    box = (cx - r, cy - r, cx + r, cy + r)
    seam = Image.new('RGB', (4 * 2 * r * 2 + 8, 4 * 2 * r), 'white')
    seam.paste(pw.crop(box).resize((8 * r, 8 * r), Image.NEAREST), (0, 0))
    seam.paste(pt.crop(box).resize((8 * r, 8 * r), Image.NEAREST), (8 * r + 8, 0))
    seam.save(out / 'seam.png')

    demo = {'race': {'n': 24, 'identical': identical, 'serial_s': serial_s, 'parallel_s': parallel_s,
                     'serial_ips': 24 / serial_s, 'parallel_ips': 24 / parallel_s, 'speedup': serial_s / parallel_s,
                     'workers': WORKERS, 'single_run': True},
            'mosaic': {'image': clic['path'], 'hw': [H, W], 'tile': TILE, 'tiles': len(tiled['tiles']),
                       'whole_s': whole_s, 'tiled_s': tiled_s, 'whole_bytes': whole_file.stat().st_size,
                       'tiled_bytes': len(tiled_blob), 'whole_psnr': psnr(whole), 'tiled_psnr': psnr(timg)},
            'evidence_files': args.evidence, 'checkpoint_sha256': session.checkpoint_sha256,
            'timeline_raw': {'serial': serial_t, 'parallel': timeline}}
    (out / 'demo.json').write_text(json.dumps(demo, indent=1, default=str))
    (out / 'index.html').write_text(page(demo, svg, evidence_section(args.evidence)))
    print(f'wrote {out / "index.html"}')


if __name__ == '__main__':
    main()
