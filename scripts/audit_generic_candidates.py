"""Coverage and entropy audit of generic runtime candidates on real saved files.

For each registry checkpoint and every photograph of the full Kodak manifest: real
encode, saved file, reread, exact reference decode, then every candidate in
hpcm_research.variants decodes the same file with audit. Records per candidate:
valid/invalid (first differing entropy step), errors, torch.compile graph breaks,
TensorRT engines/fallback subgraphs, construction and first-call cost, peak memory,
maximum pixel change and PSNR delta vs the exact decoder.

This is an audit, not a performance claim. Its only timing is a tiny same-session
development check of valid candidates on the first photograph.
Run with the research interpreter (TensorRT, CompressAI).
"""

import argparse
import json
import logging
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
from torch._dynamo.utils import counters

from hpcm_bench.measurement import comparison_identity, session_state
from hpcm_bench.protocol import sha256_file
from hpcm_bench.stage_corpus import verify_working
from hpcm_bench.validation import assert_evidence
from hpcm_research.variants import CANDIDATES, Candidate, audit, entropy_difference

MANIFEST = ROOT / 'docs/kodak-manifest.json'
WARMUPS, SAMPLES = 3, 10


class Errors(logging.Handler):
    """Keep logged errors (TensorRT's own: its exception hides the cause) and silent dynamo eager fallbacks."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines, self.fallbacks = [], []

    def emit(self, record):
        message = record.getMessage()
        if record.levelno >= logging.ERROR:
            self.lines.append(message)
        elif 'hit config.cache_size_limit' in message:  # frames past the limit run eagerly from then on
            self.fallbacks.append(message.strip())


def psnr(original, image):
    return -10 * math.log10((original.double() - image.clamp(0, 1).double()).square().mean().item())


def session_for(checkpoint_id):
    if checkpoint_id.startswith('compressai-'):
        from hpcm_research.compressai_codec import CompressaiSession
        return CompressaiSession(checkpoint_id), '.licr'
    from hpcm_research.session import ResearchHpcmSession
    return ResearchHpcmSession(checkpoint_id), '.hpcm'


def references(session, suffix, items, directory):
    """Real files and their exact decodes; the exact decoder is itself audited first."""
    directory.mkdir(parents=True)
    rows = []
    for number, item in enumerate(items):
        path = ROOT / item['path']
        if sha256_file(path) != item['sha256']:
            raise RuntimeError(f'Photograph hash differs from manifest: {path}')
        with Image.open(path) as source:
            original = torch.from_numpy(np.array(source.convert('RGB'), copy=True)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
        if list(original.shape[-2:]) != item['hw']:
            raise RuntimeError('Native image dimensions differ')
        saved = directory / f'{number:03d}{suffix}'
        encoder = session.encode_file(path, saved).get('evidence')
        blob = saved.read_bytes()
        if suffix == '.hpcm':
            exact = session.decode(blob, backend='upstream', audit=True)
            assert_evidence(exact.evidence, session.decode(blob, audit=True).evidence)  # native-overlap control
        else:
            exact = session.decode(blob, audit=True)
            if entropy_difference({**encoder, 'latents': exact.evidence['latents']}, exact.evidence) is not None:
                raise RuntimeError('CompressAI exact decode differs from its encoder')
        rows.append({'image': item['path'], 'file': saved.name, 'file_sha256': sha256_file(saved),
                     'blob': blob, 'exact': exact, 'original': original, 'psnr_db': psnr(original, exact.image)})
    return rows


def timing(call, exact):
    """Development-only: alternating candidate/exact samples on one photograph, CUDA-synchronized."""
    for _ in range(WARMUPS):
        call(), exact()
    samples = {'candidate': [], 'exact': []}
    for _ in range(SAMPLES):
        for name, function in (('candidate', call), ('exact', exact)):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            function()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
    return {'label': 'development-only; one photograph; not a performance result', 'samples_ms': samples,
            'median_ms': {name: statistics.median(values) for name, values in samples.items()}}


def run_candidate(session, name, rows, errors):
    torch._dynamo.reset()
    counters.clear()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    errors.lines.clear()
    errors.fallbacks.clear()
    converts = CANDIDATES[name][0]
    try:
        candidate = Candidate(session, name)
    except ValueError as error:
        return {'candidate': name, 'converts': converts, 'status': 'not applicable', 'reason': str(error)}
    images = []
    for row in rows:
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        record, audited = audit(candidate, row['blob'], row['exact'].evidence)
        torch.cuda.synchronize()
        record.update(image=row['image'], audit_ms=(time.perf_counter_ns() - start) / 1e6,
                      hw=list(row['exact'].image.shape[-2:]), eager_fallbacks_so_far=len(set(errors.fallbacks)))
        if audited is not None:
            record.update(finite=bool(torch.isfinite(audited.image).all()),
                          max_abs_pixel_delta_255=255 * (audited.image.clamp(0, 1) - row['exact'].image.clamp(0, 1)).abs().max().item(),
                          psnr_delta_db=psnr(row['original'], audited.image) - row['psnr_db'])
        images.append(record)
        print(name, row['image'], record['valid'], record['difference'], record['error'], flush=True)
    # A dynamo frame over its cache limit silently runs eagerly: exact, but no longer the candidate.
    valid = all(image['valid'] for image in images) and not errors.fallbacks
    first = {}
    for image in images:
        first.setdefault(tuple(image['hw']), image['audit_ms'])
    result = {
        'candidate': name, 'converts': converts, 'status': 'valid' if valid else 'eager fallback' if all(image['valid'] for image in images) else 'invalid',
        'invalid_images': sum(not image['valid'] for image in images),
        'eager_fallbacks': sorted(set(errors.fallbacks)),
        'differences': sorted({image['difference'] for image in images if image['difference']}),
        'errors': sorted({image['error'] for image in images if image['error']}),
        'construction_ms': candidate.setup_ms,
        'first_audit_ms_by_shape': {'x'.join(map(str, shape)): value for shape, value in first.items()},
        'median_audit_ms': statistics.median(image['audit_ms'] for image in images),
        'dynamo': {'unique_graphs': counters['stats']['unique_graphs'],
                   'graph_breaks': sum(counters['graph_break'].values()),
                   'graph_break_reasons': dict(counters['graph_break'])},
        'tensorrt_builds': [{**build, 'input_shapes': [list(shape) for shape in build['input_shapes']]}
                            for build in candidate.tensorrt_builds()],
        'logged_error_lines': sorted(set(errors.lines)),
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
        'images': images}
    if valid:
        result['max_abs_pixel_delta_255'] = max(image['max_abs_pixel_delta_255'] for image in images)
        result['mean_psnr_delta_db'] = statistics.mean(image['psnr_delta_db'] for image in images)
        result['worst_psnr_delta_db'] = min(image['psnr_delta_db'] for image in images)
        blob = rows[0]['blob']
        result['development_timing'] = timing(lambda: candidate.decode(blob).image, lambda: session.decode(blob).image)
    del candidate
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', nargs='+', required=True, help='HPCM or compressai- registry ids')
    parser.add_argument('--candidates', nargs='+', choices=sorted(CANDIDATES), default=list(CANDIDATES))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier audit
    verify_working()
    torch.set_num_threads(1)
    errors = Errors()
    logging.getLogger().addHandler(errors)  # TensorRT logs under names like 'torch_tensorrt [TensorRT Conversion Context]'
    logging.getLogger('torch._dynamo').addHandler(errors)  # torch loggers do not propagate to the root
    items = json.loads(MANIFEST.read_text())['images']
    if [item['id'] for item in items] != list(range(1, 25)):
        raise RuntimeError('Kodak manifest is not the full 24-image set')
    sources = [Path(__file__), *sorted((ROOT / 'hpcm_research').glob('*.py')), *sorted((ROOT / 'hpcm_codec').glob('*.py')),
               *sorted((ROOT / 'hpcm_bench').glob('*.py')), MANIFEST,
               ROOT / 'docs/research-assets.json', ROOT / 'docs/compressai-research-checkpoints.json']
    hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in sources}
    git = lambda *command: subprocess.check_output(['git', '-C', str(ROOT), *command], text=True).strip()
    try:
        import torch_tensorrt
        tensorrt = torch_tensorrt.__version__
    except Exception as error:  # recorded; TensorRT candidates then fail individually
        tensorrt = f'import failed: {type(error).__name__}: {error}'
    report = {'scope': 'entropy/coverage audit on the full Kodak manifest (24 images); one process; not a performance result',
              'checkpoints': args.checkpoints, 'candidates': args.candidates, 'source_sha256': hashes,
              'source_revision': git('rev-parse', 'HEAD'), 'uncommitted_changes': git('status', '--porcelain').splitlines(),
              'torch_tensorrt': tensorrt, 'identity': comparison_identity(torch), 'started': session_state(),
              'validity': 'all 12 residual-symbol/table-index vectors (HPCM) or hyper/indexes/symbols (CompressAI) and the '
                          'latents equal the exact decoder on every saved file, the plain decode reproduces the audited pixels, '
                          'and no dynamo frame fell back to eager (otherwise status "eager fallback" or "invalid")',
              'results': {}}
    for checkpoint_id in args.checkpoints:
        session, suffix = session_for(checkpoint_id)
        rows = references(session, suffix, items, output / checkpoint_id / 'files')
        results = report['results'][checkpoint_id] = {'checkpoint_sha256': session.checkpoint_sha256,
                                                      'images': [{key: row[key] for key in ('image', 'file', 'file_sha256', 'psnr_db')} for row in rows],
                                                      'candidates': {}}
        for name in args.candidates:
            result = run_candidate(session, name, rows, errors)
            (output / checkpoint_id / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
            results['candidates'][name] = {key: value for key, value in result.items() if key != 'images'}
            (output / 'partial.json').write_text(json.dumps(report, indent=2) + '\n')
        if sha256_file(session.paths.checkpoint if suffix == '.hpcm' else ROOT / session.entry['path']) != session.checkpoint_sha256:
            raise RuntimeError('Checkpoint changed during audit')
        del session, rows
        torch.cuda.empty_cache()
    verify_working()
    if any(sha256_file(ROOT / name) != value for name, value in hashes.items()):
        raise RuntimeError('Source, registry or manifest changed during audit')
    report.update(finished=session_state(), final_guards_passed=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'partial.json').unlink()
    for checkpoint_id, results in report['results'].items():
        for name, result in results['candidates'].items():
            print(checkpoint_id, name, result['status'], result.get('differences'), result.get('errors'), flush=True)


if __name__ == '__main__':
    main()
