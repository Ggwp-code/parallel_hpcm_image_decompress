"""Real GPU measurements for the decoder ladder: seven HPCM decoder rungs on one photo, and Kodak throughput.

Rungs run one after another, never concurrently. Every time is torch.cuda.synchronize()-bracketed monotonic ns,
reported in ms from its pass's t0. Results follow recording format version 2 (the `data` part; the caller adds kind/meta).
"""
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import crop_image
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_demo import photos
from hpcm_parallel.decoder import decode_batch
from hpcm_parallel.tiles import decode_tiled, encode_tiled, tile_grid

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = 'hpcm-base-mse-0.0067'
RUNGS = [('stock', 'Stock HPCM', 'whole'),
         ('native', '+ native rANS decoder', 'whole'),
         ('overlap', '+ CPU/GPU overlap', 'whole'),
         ('tiles512-1', '+ split into 512 px tiles, 1 worker', 't512'),
         ('tiles512-4', '+ 4 workers on those tiles', 't512'),
         ('tiles256-4', '256 px tiles, 4 workers', 't256'),
         ('fp16', 'FP16 synthesis (changes pixels)', 'whole')]
TILE = {'t512': 512, 't256': 256}
SUFFIX = {'whole': '.hpcm', 't512': '.t512.hpcmt', 't256': '.t256.hpcmt'}
ANATOMY_LABEL = 'instrumented pass, not the timed one'
SEAM, MAX_SEAMS, THUMB = 96, 3, 256


def _ms(ns, t0):
    return (ns - t0) / 1e6


def _pil(t):
    return Image.fromarray((t[0].float().clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0).cpu().numpy())


def _bytes(im, fmt):
    buf = io.BytesIO()
    im.save(buf, fmt, **({'quality': 90} if fmt == 'JPEG' else {}))
    return buf.getvalue()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def gpu_power():
    """Enforced and default GPU power limit in W (a power-capped GPU silently runs slow); None per unknown field."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=enforced.power.limit,power.default_limit',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
        fields = out.stdout.splitlines()[0].split(',')
    except Exception:
        fields = []

    def watts(i):
        try:
            v = float(fields[i])
        except (IndexError, ValueError):  # '[N/A]' and garbage
            return None
        return v if math.isfinite(v) else None

    return {'gpu_power_limit_w': watts(0), 'gpu_power_default_w': watts(1)}


def meta(session, power_before=None):
    power = gpu_power()
    if power_before is not None:
        limit, default = 'gpu_power_limit_w', 'gpu_power_default_w'
        power[limit] = min((v for v in (power_before[limit], power[limit]) if v is not None), default=None)
        if power[default] is None:
            power[default] = power_before[default]
    rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'checkpoint_sha256': session.checkpoint_sha256,
            'gpu': torch.cuda.get_device_name(), 'source_revision': rev or 'unknown', **power}


def _saved(directory, stem, makers, progress):
    """Saved files {suffix: bytes}: encoded once with exclusive writes, then only reread and digest-checked.

    A changed or half-written set raises; it is never re-encoded or overwritten.
    """
    directory = Path(directory)
    record = directory / f'{stem}.json'
    paths = {s: directory / f'{stem}{s}' for s in makers}
    out = {}
    if record.exists():
        digests = json.loads(record.read_text())['files']
        for s, p in paths.items():
            if not p.is_file():
                raise ValueError(f'Saved file is missing: {p}')
            out[s] = p.read_bytes()
            if digests.get(s) != _sha(out[s]):
                raise ValueError(f'Saved file changed on disk, not re-encoding: {p}')
        progress(f'{stem}: reused saved files', 'done', 0.0)
        return out
    if any(p.exists() for p in paths.values()):  # shortcut: no repair of a crashed encode, delete the files by hand
        raise ValueError(f'Saved files for {stem} have no digest record; remove them to encode again')
    directory.mkdir(parents=True, exist_ok=True)
    created = []  # only what this call wrote, so a failed encode leaves nothing half-written
    try:
        for s, make in makers.items():
            label = f'Encode {stem}{s}'
            progress(label, 'running', None)
            start = time.monotonic_ns()
            created.append(paths[s])
            make(paths[s])
            out[s] = paths[s].read_bytes()  # decode what was saved, not what was in memory
            torch.cuda.synchronize()
            progress(label, 'done', _ms(time.monotonic_ns(), start))
        created.append(record)
        with open(record, 'xb') as f:
            f.write(json.dumps({'files': {s: _sha(d) for s, d in out.items()}}).encode())
    except BaseException:
        for p in created:
            p.unlink(missing_ok=True)
        raise
    return out


def _load(path):
    with Image.open(path) as im:
        rgb = np.array(im.convert('RGB'), copy=True)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255


def _write_new(path, data):
    with open(path, 'xb') as f:
        f.write(data)
    return data


def prepare_photo(session, dataset, stem, files_dir, progress):
    items = [i for i in photos.catalog(dataset) if i['stem'] == stem]
    if len(items) != 1:
        raise ValueError(f'Unknown photograph: {dataset}/{stem}')
    item = items[0]
    src = photos.check(item)
    original = _load(src)
    H, W = original.shape[-2:]

    def whole(p):
        session.encode_file(src, p)

    def tiled(size):
        return lambda p: _write_new(p, encode_tiled(session, original, size))

    saved = _saved(Path(files_dir) / dataset, stem,
                   {SUFFIX['whole']: whole, SUFFIX['t512']: tiled(512), SUFFIX['t256']: tiled(256)}, progress)
    blobs = {k: saved[SUFFIX[k]] for k in SUFFIX}
    progress('Check the stock decoder on this file', 'running', None)
    start = time.monotonic_ns()
    session.decode(blobs['whole'], backend='upstream')  # preflight, untimed: the preserved coder reads unbounded
    torch.cuda.synchronize()
    progress('Check the stock decoder on this file', 'done', _ms(time.monotonic_ns(), start))
    files = {'whole': {'bytes': len(blobs['whole'])}}
    for k, size in TILE.items():
        files[k] = {'bytes': len(blobs[k]), 'tiles': len(tile_grid(H, W, size))}
    return {'item': item, 'dataset': dataset, 'blobs': blobs, 'files': files, 'original': original}


def _stock(session, blob):
    """Same path as scripts/evaluate_parallel_decoding.py upstream_decode; the blob was preflighted."""
    if ('_hpcm_execution_variant' in session.model.__dict__
            or '_hpcm_native_backend' in sys.modules['src.entropy_models'].__dict__):
        raise RuntimeError('A session decoder patch is active; the stock rung needs the unpatched model')
    with torch.inference_mode():
        encoded = unpack_bitstream(blob, session.checkpoint_sha256)
        return crop_image(session.model.decompress(encoded['strings'], encoded['shape'])['x_hat'], encoded['original_hw'])


def _timed(call):
    """One untimed warm-up on this thread, then a timed run: (result, ms, t0_ns)."""
    call()
    torch.cuda.synchronize()
    t0 = time.monotonic_ns()
    out = call()
    torch.cuda.synchronize()
    return out, _ms(time.monotonic_ns(), t0), t0


def race(session, decoders, prepared, rungs, ticks, progress, emit):
    blobs, original = prepared['blobs'], prepared['original']
    H, W = original.shape[-2:]

    def psnr(t):
        return float(10 * torch.log10(1 / ((t.float() - original) ** 2).mean()))

    calls = {'stock': lambda: _stock(session, blobs['whole']),
             'native': lambda: session.decode(blobs['whole'], backend='native-serial').image,
             'overlap': lambda: session.decode(blobs['whole'], backend='native-overlap').image,
             'tiles512-1': lambda: decode_tiled(decoders[1], blobs['t512']),
             'tiles512-4': lambda: decode_tiled(decoders[4], blobs['t512']),
             'tiles256-4': lambda: decode_tiled(decoders[4], blobs['t256']),
             'fp16': lambda: session.decode(blobs['whole'], synthesis='fp16').image}
    wanted = set(rungs)
    refs_failed = {}
    images = {}  # rung id -> image; also the serial references 'tiles256-1' and an untimed 'stock'/'tiles512-1'
    untimed = [('stock', {'native', 'overlap'}, calls['stock']),
               ('tiles512-1', {'tiles512-4'}, lambda: decode_tiled(decoders[1], blobs['t512'])['image']),
               ('tiles256-1', {'tiles256-4'}, lambda: decode_tiled(decoders[1], blobs['t256'])['image'])]
    for name, need, call in untimed:  # references run untimed when their own rung is not ticked
        if name not in wanted and wanted & need:
            try:
                images[name] = call()
            except Exception as exc:  # its dependants then report why they have no verdict
                refs_failed[name] = f'{type(exc).__name__}: {exc}'
                torch.cuda.empty_cache()
    results, files = [], {}
    for rid, label, kind in RUNGS:
        if rid not in wanted:
            continue
        progress(label, 'running', None)
        result = {'id': rid, 'label': label}
        try:
            out, ms, t0 = _timed(calls[rid])
            image = out['image'] if isinstance(out, dict) else out
            result.update({'ms': ms, 'img': f'rungs/{rid}.jpg', 'psnr_db': psnr(image), 'file': kind, 'tiles': None})
            if isinstance(out, dict):
                result['tiles'] = [{'top': top, 'left': left, 'h': h, 'w': w, 'start_ms': _ms(r['start_ns'], t0),
                                    'end_ms': _ms(r['end_ns'], t0), 'worker': r['worker']}
                                   for (top, left, h, w), r in zip(tile_grid(H, W, TILE[kind]), out['tiles'])]
            images[rid] = image
            against = {'native': 'stock', 'overlap': 'stock', 'tiles512-4': 'tiles512-1', 'tiles256-4': 'tiles256-1'}.get(rid)
            if against is None:  # stock and tiles512-1 are the references; fp16 is never exact
                result['exact'] = {'against': None, 'equal': None}
            else:
                ref = images.get(against)
                result['exact'] = {'against': against, 'equal': None if ref is None else bool(torch.equal(image, ref))}
                if ref is None:
                    result['exact']['reference_error'] = refs_failed.get(against, f'{against} did not complete')
            result['reference'] = ticks.get(rid)
            files[result['img']] = _bytes(_pil(image), 'JPEG')
        except Exception as exc:  # e.g. OOM: this rung only; the race continues
            torch.cuda.empty_cache()
            result = {'id': rid, 'label': label, 'error': f'{type(exc).__name__}: {exc}'}
        results.append(result)
        progress(label, 'done', result.get('ms'))
        emit(result)

    anatomy = {'label': ANATOMY_LABEL}
    progress('Instrumented pass (' + ANATOMY_LABEL + ')', 'running', None)
    for key, run in (('whole', lambda tl: decode_batch(session, [blobs['whole']], timeline=tl)),
                     ('tiles512-4', lambda tl: decode_tiled(decoders[4], blobs['t512'], timeline=tl)['tiles'])):
        if key == 'tiles512-4' and 'tiles512-4' not in wanted:
            continue
        tl = []
        try:
            torch.cuda.synchronize()
            t0 = time.monotonic_ns()
            out = run(tl)
            torch.cuda.synchronize()
            worker = (lambda i: 0) if key == 'whole' else (lambda i: out[i]['worker'])
            anatomy[key] = [[ph, i, worker(i), _ms(s, t0), _ms(e, t0)] for ph, i, s, e in tl]
        except Exception as exc:
            anatomy[key] = None
            anatomy[f'{key}_error'] = f'{type(exc).__name__}: {exc}'
    progress('Instrumented pass (' + ANATOMY_LABEL + ')', 'done', None)

    seams = []
    whole = next((images[r] for r in ('overlap', 'stock', 'native') if r in images), None)
    tiled = next((images[r] for r in ('tiles512-4', 'tiles512-1') if r in images), None)
    if whole is not None and tiled is not None:
        pw, pt = _pil(whole), _pil(tiled)
        # interior vertical tile boundaries, cropped at the middle row (clamped inside the image)
        for x0 in range(512, W, 512)[:MAX_SEAMS]:
            left = min(max(x0 - SEAM // 2, 0), max(W - SEAM, 0))
            top = min(max(H // 2 - SEAM // 2, 0), max(H - SEAM, 0))
            box = (left, top, left + SEAM, top + SEAM)
            k = len(seams)
            files[f'seams/whole-{k}.png'] = _bytes(pw.crop(box), 'PNG')
            files[f'seams/t512-{k}.png'] = _bytes(pt.crop(box), 'PNG')
            seams.append({'x': x0, 'y': H // 2, 'size': SEAM, 'whole': f'seams/whole-{k}.png',
                          'tiled': f'seams/t512-{k}.png'})
    item = prepared['item']
    photo = {'dataset': prepared['dataset'], 'stem': item['stem'], 'path': item['path'], 'hw': [H, W],
             'files': prepared['files']}
    return {'photo': photo, 'rungs': results, 'anatomy': anatomy, 'seams': seams}, files


def _kodak_files(session, files_dir, progress):
    """(blobs, hws) of the 24 saved Kodak files; with no session, a missing set raises instead of encoding."""
    def make(src):
        def encode(p):
            if session is None:
                raise ValueError('Kodak files are not prepared; run prepare_kodak first')
            session.encode_file(src, p)
        return encode

    blobs, hws = [], []
    for item in photos.catalog('kodak'):
        saved = _saved(Path(files_dir) / 'kodak', item['stem'], {SUFFIX['whole']: make(photos.check(item))}, progress)
        blobs.append(saved[SUFFIX['whole']])
        hws.append(tuple(item['hw']))
    return blobs, hws


def prepare_kodak(session, files_dir, progress):
    """Encode the 24 Kodak photos once, or reuse them after the digest check."""
    _kodak_files(session, files_dir, progress)


def kodak(session, decoders, files_dir, workers, ticks, progress, emit):
    blobs, hws = _kodak_files(None, files_dir, progress)  # never encodes
    firsts = {}  # first photo of each distinct resolution (landscape and portrait)
    for hw, blob in zip(hws, blobs):
        firsts.setdefault(hw, blob)

    def serial():
        for blob in firsts.values():  # untimed warm-ups on the calling thread
            session.decode(blob)
        images, spans = [], []
        torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        for blob in blobs:
            s = time.monotonic_ns()
            images.append(session.decode(blob).image.clone())
            torch.cuda.synchronize()
            spans.append((_ms(s, t0), _ms(time.monotonic_ns(), t0), 0))
        return images, spans, _ms(time.monotonic_ns(), t0)

    def parallel(w):
        decoders[w].decode_all(list(firsts.values()) + blobs[:w])  # untimed warm-ups of every worker
        torch.cuda.synchronize()
        t0 = time.monotonic_ns()
        results = decoders[w].decode_all(blobs)
        torch.cuda.synchronize()
        wall = _ms(time.monotonic_ns(), t0)
        errors = [r['error'] for r in results if r['error']]
        if errors:
            raise RuntimeError(f'parallel decode failed: {errors[0]}')
        return [r['image'] for r in results], [(_ms(r['start_ns'], t0), _ms(r['end_ns'], t0), r['worker']) for r in results], wall

    progress('Serial decode of the 24 photos', 'running', None)
    ref, ref_spans, ref_wall = serial()
    progress('Serial decode of the 24 photos', 'done', ref_wall)
    files = {}
    for i, img in enumerate(ref):
        thumb = _pil(img)
        thumb.thumbnail((THUMB, THUMB))
        files[f'kodak/thumb-{i + 1:02d}.jpg'] = _bytes(thumb, 'JPEG')
    runs = []
    for w in workers:
        label = f'{w} worker' + ('s' if w > 1 else '')
        if w == 1:
            images, spans, wall = ref, ref_spans, ref_wall  # the serial pass is the 1-worker run
        else:
            progress(label, 'running', None)
            images, spans, wall = parallel(w)
            progress(label, 'done', wall)
        run = {'workers': w, 'wall_ms': wall, 'identical': sum(bool(torch.equal(a, b)) for a, b in zip(ref, images)),
               'photos': [{'id': i + 1, 'start_ms': s, 'end_ms': e, 'worker': k, 'thumb': f'kodak/thumb-{i + 1:02d}.jpg'}
                          for i, (s, e, k) in enumerate(spans)]}
        runs.append(run)
        emit(run)
    return {'runs': runs, 'reference': ticks}, files
