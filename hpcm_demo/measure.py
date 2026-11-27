"""Real GPU measurements for the live demo: the serial-vs-parallel race and the whole-vs-tiled decode.

Results follow recording format version 1; every time is in ms from its pass's t0 (taken after a CUDA synchronize).
"""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from hpcm_parallel.tiles import decode_tiled, encode_tiled, tile_grid

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = 'hpcm-base-mse-0.0067'
WORKERS, TILE = 4, 512
SEAM, MAX_SEAMS, THUMB = 96, 3, 256


def _ms(ns, t0):
    return (ns - t0) / 1e6


def _pil(t):
    return Image.fromarray((t[0].float().clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0).cpu().numpy())


def _bytes(im, fmt):
    buf = io.BytesIO()
    im.save(buf, fmt, **({'quality': 90} if fmt == 'JPEG' else {}))
    return buf.getvalue()


def _check(item):
    if hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() != item['sha256']:
        raise RuntimeError(f'Photograph digest mismatch: {item["path"]}')


def meta(session):
    rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'checkpoint_sha256': session.checkpoint_sha256,
            'gpu': torch.cuda.get_device_name(), 'source_revision': rev or 'unknown'}


def prepare(session, decoder, files_dir):
    """Encode the 24 Kodak photos and the first CLIC photo (whole and tiled) to saved files, reread them, warm up."""
    files_dir = Path(files_dir)
    files_dir.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
    assert len(entries) == 24, len(entries)
    kodak = []
    for e in entries:
        _check(e)
        dst = files_dir / f'kodak-{e["id"]:02d}.hpcm'
        session.encode_file(ROOT / e['path'], dst)
        kodak.append({'id': e['id'], 'blob': dst.read_bytes(), 'hw': e['hw']})
    item = json.loads((ROOT / 'docs/clic2020-native-manifest.json').read_text())['images'][0]
    _check(item)
    src = ROOT / item['path']
    with Image.open(src) as im:
        rgb = np.array(im.convert('RGB'), copy=True)
    original = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).cuda()
    whole_path, tiled_path = files_dir / 'clic-0.hpcm', files_dir / 'clic-0.hpcmt'
    session.encode_file(src, whole_path)
    with open(tiled_path, 'xb') as f:  # never overwrite
        f.write(encode_tiled(session, original, TILE))
    clic = {'path': item['path'], 'hw': list(original.shape[-2:]), 'original': original,
            'whole_blob': whole_path.read_bytes(), 'tiled_blob': tiled_path.read_bytes()}
    blobs = [k['blob'] for k in kodak]
    session.decode(blobs[0])  # untimed warm-ups of the serial, parallel and tiled paths
    firsts = {}  # first photo of each distinct resolution (landscape and portrait)
    for k in kodak:
        firsts.setdefault(tuple(k['hw']), k['blob'])
    decoder.decode_all(list(firsts.values()) + blobs[:WORKERS])
    session.decode(clic['whole_blob'])
    decode_tiled(decoder, clic['tiled_blob'])
    torch.cuda.synchronize()
    return {'kodak': kodak, 'clic': clic}


def measure_race(session, decoder, kodak):
    blobs = [k['blob'] for k in kodak]
    session.decode(blobs[0])  # untimed: per-thread cuBLAS/cuDNN handles are created on the calling thread
    serial, serial_iv = [], []
    torch.cuda.synchronize()
    t0 = time.monotonic_ns()
    for b in blobs:
        s = time.monotonic_ns()
        serial.append(session.decode(b).image.clone())
        torch.cuda.synchronize()
        serial_iv.append((_ms(s, t0), _ms(time.monotonic_ns(), t0)))
    serial_wall = _ms(time.monotonic_ns(), t0)

    timeline = []
    torch.cuda.synchronize()
    t0 = time.monotonic_ns()
    results = decoder.decode_all(blobs, timeline=timeline)
    torch.cuda.synchronize()
    parallel_wall = _ms(time.monotonic_ns(), t0)
    errors = [r['error'] for r in results if r['error']]
    if errors:
        raise RuntimeError(f'parallel decode failed: {errors[0]}')

    photos, files, identical = [], {}, 0
    for i, (k, a, r) in enumerate(zip(kodak, serial, results)):
        same = bool(torch.equal(a, r['image']))
        identical += same
        n = f'{k["id"]:02d}'
        thumb = _pil(a)
        thumb.thumbnail((THUMB, THUMB))
        files[f'race/thumb-{n}.jpg'] = _bytes(thumb, 'JPEG')
        files[f'race/diff-{n}.jpg'] = _bytes(_pil(((a - r['image']).abs() * 50).clamp(0, 1)), 'JPEG')
        photos.append({'id': k['id'], 'thumb': f'race/thumb-{n}.jpg', 'diff': f'race/diff-{n}.jpg', 'identical': same,
                       'serial': list(serial_iv[i]), 'parallel': [_ms(r['start_ns'], t0), _ms(r['end_ns'], t0)],
                       'worker': r['worker']})
    phases = [[ph, idx, results[idx]['worker'], _ms(s, t0), _ms(e, t0)] for ph, idx, s, e in timeline]
    return {'workers': WORKERS, 'serial_wall_ms': serial_wall, 'parallel_wall_ms': parallel_wall,
            'identical': identical, 'photos': photos, 'phases': phases}, files


def measure_tiles(session, decoder, clic):
    x, H, W = clic['original'], *clic['hw']
    session.decode(clic['whole_blob'])  # untimed warm-up on the calling thread
    decode_tiled(decoder, clic['tiled_blob'])

    def psnr(t):
        return float(10 * torch.log10(1 / ((t.float() - x) ** 2).mean()))

    torch.cuda.synchronize()
    t0 = time.monotonic_ns()
    whole = session.decode(clic['whole_blob']).image
    torch.cuda.synchronize()
    whole_wall = _ms(time.monotonic_ns(), t0)

    torch.cuda.synchronize()
    t0 = time.monotonic_ns()
    out = decode_tiled(decoder, clic['tiled_blob'])
    torch.cuda.synchronize()
    tiled_wall = _ms(time.monotonic_ns(), t0)
    timg = out['image']

    tiles = [{'top': top, 'left': left, 'h': h, 'w': w, 'start_ms': _ms(r['start_ns'], t0),
              'end_ms': _ms(r['end_ns'], t0), 'worker': r['worker']}
             for (top, left, h, w), r in zip(tile_grid(H, W, TILE), out['tiles'])]
    pw, pt = _pil(whole), _pil(timg)
    files = {'tiles/whole.jpg': _bytes(pw, 'JPEG'), 'tiles/tiled.jpg': _bytes(pt, 'JPEG')}
    seams = []
    # interior vertical tile boundaries, cropped at the middle row (clamped inside the image)
    for x0 in range(TILE, W, TILE)[:MAX_SEAMS]:
        left = min(max(x0 - SEAM // 2, 0), max(W - SEAM, 0))
        top = min(max(H // 2 - SEAM // 2, 0), max(H - SEAM, 0))
        box = (left, top, left + SEAM, top + SEAM)
        k = len(seams)
        files[f'tiles/seam-whole-{k}.png'] = _bytes(pw.crop(box), 'PNG')
        files[f'tiles/seam-tiled-{k}.png'] = _bytes(pt.crop(box), 'PNG')
        seams.append({'x': x0, 'y': H // 2, 'size': SEAM, 'whole': f'tiles/seam-whole-{k}.png',
                      'tiled': f'tiles/seam-tiled-{k}.png'})
    return {'image': clic['path'], 'hw': [H, W], 'tile': TILE, 'workers': WORKERS,
            'whole': {'img': 'tiles/whole.jpg', 'wall_ms': whole_wall, 'bytes': len(clic['whole_blob']), 'psnr_db': psnr(whole)},
            'tiled': {'img': 'tiles/tiled.jpg', 'wall_ms': tiled_wall, 'bytes': len(clic['tiled_blob']),
                      'psnr_db': psnr(timg), 'shape_ok': tuple(timg.shape[-2:]) == (H, W), 'tiles': tiles},
            'seams': seams}, files
