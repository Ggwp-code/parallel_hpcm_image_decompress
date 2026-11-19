"""Cross-device entropy exactness: files encoded on one device, audited decodes on another.

encode: real Kodak photographs -> saved containers, reread, and the encoder of record's evidence
  (HPCM: the 12 residual-symbol/table-index vectors the encoder wrote; CompressAI: indexes, symbols,
  hyperlatent) plus the latents and exact reconstruction of that device's own exact decode, which must
  reproduce the encoder's entropy decisions. manifest.json holds every SHA-256 and the device identity.
decode: verify every hash first (fail closed), then decode every file on --device with each exact backend
  and each candidate in hpcm_research.variants (eager-g_s-tf32/fp16 are the synthesis.py variants), audited
  by variants.audit against the stored encoder evidence. A mismatch is a result, never hidden.
Run with the research interpreter (CompressAI, Torch-TensorRT). Output directories must be new.
"""

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from hpcm_bench.measurement import comparison_identity
from hpcm_bench.protocol import sha256_file
from hpcm_bench.validation import assert_evidence
from hpcm_research.variants import CANDIDATES, Candidate, audit, entropy_difference
from scripts.audit_generic_candidates import Errors, psnr, session_for

MANIFEST = ROOT / 'docs/kodak-manifest.json'
CHECKPOINTS = ('hpcm-base-mse-0.0067', 'hpcm-large-mse-0.0067', 'compressai-hyperprior-mse-1', 'compressai-hyperprior-mse-6')
SOURCES = ('scripts/cross_device_exactness.py', 'scripts/audit_generic_candidates.py', 'hpcm_research/variants.py',
           'hpcm_research/synthesis.py', 'hpcm_research/session.py', 'hpcm_research/compressai_codec.py',
           'hpcm_research/container.py', 'hpcm_codec/session.py', 'hpcm_bench/validation.py',
           'hpcm_bench/native_runtime.py', 'hpcm_bench/variants.py', 'native/stage_ans.cpp')


def kodak():
    items = json.loads(MANIFEST.read_text())['images']
    if [item['id'] for item in items] != list(range(1, 25)):
        raise RuntimeError('Kodak manifest is not the full 24-image set')
    return items


def provenance(device):
    try:
        revision = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True,
                                           stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = (ROOT / 'BUNDLE_REVISION').read_text().strip()  # a bundle is a git archive of this commit
    try:
        import torch_tensorrt
        tensorrt = torch_tensorrt.__version__
    except Exception as error:  # recorded; TensorRT candidates are then not run
        tensorrt = f'import failed: {type(error).__name__}: {error}'
    import compressai
    native = sorted((ROOT / '.runtime').glob('*/*.so'))
    return {'device': device, 'identity': comparison_identity(torch), 'torch': torch.__version__,
            'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'python': sys.version,
            'platform': platform.platform(), 'compressai': compressai.__version__, 'torch_tensorrt': tensorrt,
            'native_sha256': {str(path.relative_to(ROOT)): sha256_file(path) for path in native},
            'source_revision': revision, 'source_sha256': {name: sha256_file(ROOT / name) for name in SOURCES}}


def encode(output, checkpoints, items):
    """Encoder of record: saved files and evidence; its own exact decode must reproduce the encoder."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'role': 'encoder of record', 'dataset': 'kodak', 'full_kodak': len(items) == 24,
                'checkpoint_ids': list(checkpoints), 'checkpoints': [],
                'evidence': 'HPCM steps = the 12 (residual symbols, table indices) vectors passed to the encoder; '
                            'latents and reconstruction = this device\'s exact upstream decode (the encoder runs no g_s). '
                            'CompressAI indexes/symbols/hyper from the encoder; latents/reconstruction from its exact decode.'}
    for checkpoint_id in checkpoints:
        session, suffix = session_for(checkpoint_id)
        directory = output / checkpoint_id
        directory.mkdir()
        rows = []
        for number, item in enumerate(items):
            source = ROOT / item['path']
            if sha256_file(source) != item['sha256']:
                raise RuntimeError(f'Photograph hash differs from manifest: {source}')
            saved = directory / f'{number:03d}{suffix}'
            if suffix == '.hpcm':
                steps, model = [], session.model
                write = model.compress_symbols

                def record(symbols, indexes, *rest):
                    steps.append((symbols.detach().reshape(-1).cpu().int().clone(),
                                  indexes.detach().reshape(-1).cpu().int().clone()))
                    return write(symbols, indexes, *rest)

                model.compress_symbols = record
                try:
                    session.encode_file(source, saved)
                finally:
                    model.__dict__.pop('compress_symbols', None)
                blob = saved.read_bytes()
                exact = session.decode(blob, backend='upstream', audit=True)
                assert_evidence(exact.evidence, session.decode(blob, audit=True).evidence)  # native-overlap control
                evidence = {'steps': steps}
            else:
                evidence = session.encode_file(source, saved)['evidence']
                blob = saved.read_bytes()
                exact = session.decode(blob, audit=True)
            evidence['latents'] = exact.evidence['latents'].cpu()
            difference = entropy_difference(evidence, {**exact.evidence, 'latents': evidence['latents']})
            if difference is not None:
                raise RuntimeError(f'Encoder device does not decode its own file exactly ({difference}): {saved}')
            evidence['reconstruction'] = exact.image.cpu()
            evidence_path = directory / f'{number:03d}.evidence.pt'
            with evidence_path.open('xb') as stream:
                torch.save(evidence, stream)
            if not torch.equal(torch.load(evidence_path, weights_only=True)['reconstruction'], evidence['reconstruction']):
                raise RuntimeError('Stored evidence does not reread exactly')
            rows.append({'image': item['path'], 'image_sha256': item['sha256'], 'hw': list(exact.image.shape[-2:]),
                         'file': saved.name, 'file_sha256': sha256_file(saved), 'container_bytes': len(blob),
                         'evidence': evidence_path.name, 'evidence_sha256': sha256_file(evidence_path)})
            print(checkpoint_id, item['path'], 'encoded', flush=True)
        path = ROOT / session.entry['path']
        if sha256_file(path) != session.checkpoint_sha256:
            raise RuntimeError('Checkpoint changed during encoding')
        manifest['checkpoints'].append({'id': checkpoint_id, 'checkpoint_sha256': session.checkpoint_sha256,
                                        'checkpoint_path': session.entry['path'], 'suffix': suffix, 'images': rows})
        del session
        torch.cuda.empty_cache()
    manifest['provenance'] = provenance('cuda')
    with (output / 'manifest.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')


def verify(source, manifest):
    """Every checkpoint, photograph, file and evidence hash, before any decode."""
    for entry in manifest['checkpoints']:
        expected = [(ROOT / entry['checkpoint_path'], entry['checkpoint_sha256'])]
        for row in entry['images']:
            expected += [(ROOT / row['image'], row['image_sha256']), (source / entry['id'] / row['file'], row['file_sha256']),
                         (source / entry['id'] / row['evidence'], row['evidence_sha256'])]
        for path, digest in expected:
            if not path.is_file() or sha256_file(path) != digest:
                raise RuntimeError(f'Hash verification failed: {path}')


class Exact:
    """An exact decoder backend, audited by variants.audit exactly like a candidate."""

    def __init__(self, session, backend):
        self.session, self.backend, self.eager_fallbacks = session, backend, []

    def decode(self, blob, *, audit=False):
        if self.backend is None:  # CompressAI has one exact decoder
            return self.session.decode(blob, audit=audit)
        return self.session.decode(blob, backend=self.backend, audit=audit)


def to_cpu(model):
    model.cpu()
    # Upstream HPCM builds a constant all-ones adaptive_params_list (not in the checkpoint) with device='cuda'
    # as a plain list that Module.cpu() skips. Same values, only placed on the CPU; no codec source changes.
    if hasattr(model, 'adaptive_params_list'):
        model.adaptive_params_list = [value.cpu() for value in model.adaptive_params_list]


def outcome(record):
    if record['valid']:
        return 'pass'
    return 'entropy mismatch' if record['difference'] else 'error' if record['error'] else 'eager fallback'


def decode_with(name, decoder, rows, device):
    images = []
    for row in rows:
        record, audited = audit(decoder, row['blob'], row['expected'])
        record.update(image=row['image'], outcome=outcome(record))
        if audited is not None:
            image, reference = audited.image.clamp(0, 1), row['reference'].clamp(0, 1)
            identical = torch.equal(image, reference)
            record.update(pixels_identical_to_encoder_exact=identical, finite=bool(torch.isfinite(audited.image).all()),
                          max_abs_pixel_delta_255=255 * (image - reference).abs().max().item(),
                          psnr_vs_encoder_exact_db=None if identical else psnr(reference, image))
        images.append(record)
        print(device, name, row['image'], record['outcome'], record['difference'], record['error'], flush=True)
    counts = Counter(image['outcome'] for image in images)
    return {'status': 'run', 'counts': dict(counts), 'images_total': len(images), 'all_pass': counts['pass'] == len(images),
            'pixel_identical_images': sum(bool(image.get('pixels_identical_to_encoder_exact')) for image in images),
            'max_abs_pixel_delta_255': max((image['max_abs_pixel_delta_255'] for image in images
                                            if 'max_abs_pixel_delta_255' in image), default=None),
            'eager_fallbacks': list(decoder.eager_fallbacks), 'images': images}


def decode(source, output, device):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    manifest = json.loads((source / 'manifest.json').read_text())
    verify(source, manifest)
    output.mkdir(parents=True)
    errors = Errors()
    logging.getLogger().addHandler(errors)  # TensorRT logs its build causes; its exception alone hides them
    try:
        import torch_tensorrt  # noqa: F401
        tensorrt = None
    except Exception as error:
        tensorrt = f'not run: torch_tensorrt import failed: {type(error).__name__}: {error}'
    report = {'leg': f'{manifest["provenance"]["identity"]["hardware"]["gpu_name"]} encode -> {device} decode',
              'input': str(source), 'input_manifest_sha256': sha256_file(source / 'manifest.json'),
              'encoder': manifest['provenance'], 'full_kodak': manifest['full_kodak'], 'results': {}}
    for entry in manifest['checkpoints']:
        session, _ = session_for(entry['id'])
        if session.checkpoint_sha256 != entry['checkpoint_sha256']:
            raise RuntimeError('Checkpoint differs from the encoder of record')
        if device == 'cpu':
            to_cpu(session.model)
        rows = []
        for row in entry['images']:
            stored = torch.load(source / entry['id'] / row['evidence'], weights_only=True)
            stored['latents'] = stored['latents'].to(device)
            rows.append({'image': row['image'], 'blob': (source / entry['id'] / row['file']).read_bytes(),
                         'expected': stored, 'reference': stored.pop('reconstruction').to(device)})
        backends = ('upstream', 'native-serial', 'native-overlap') if entry['suffix'] == '.hpcm' else (None,)
        results = report['results'][entry['id']] = {}
        for backend in backends:
            name = 'exact' if backend is None else f'exact-{backend}'
            results[name] = decode_with(name, Exact(session, backend), rows, device)
        for name, (converts, method, _, _) in CANDIDATES.items():
            torch._dynamo.reset()  # each candidate gets its own dynamo cache and recompile budget
            errors.lines.clear()
            reason = ('not run: TensorRT engines need CUDA' if device == 'cpu' else tensorrt) if method == 'tensorrt' else None
            if reason is None:
                try:
                    candidate = Candidate(session, name)
                except ValueError as error:
                    reason = f'not applicable: {error}'
            if reason is not None:
                results[name] = {'status': reason, 'converts': converts}
                print(device, name, reason, flush=True)
                continue
            results[name] = {**decode_with(name, candidate, rows, device), 'converts': converts,
                             'tensorrt_builds': [{**build, 'input_shapes': [list(shape) for shape in build['input_shapes']]}
                                                 for build in candidate.tensorrt_builds()],
                             'logged_error_lines': sorted(set(errors.lines))}
            del candidate
        (output / 'partial.json').write_text(json.dumps(report, indent=2) + '\n')
        del session, rows
        torch.cuda.empty_cache()
    report['provenance'] = provenance(device)
    report['summary'] = {checkpoint: {name: result.get('counts', result['status']) for name, result in results.items()}
                         for checkpoint, results in report['results'].items()}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'partial.json').unlink()
    for checkpoint, results in report['summary'].items():
        for name, counts in results.items():
            print(checkpoint, name, counts, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    encoder = commands.add_parser('encode')
    encoder.add_argument('--output', type=Path, required=True)
    encoder.add_argument('--checkpoints', nargs='+', default=list(CHECKPOINTS), help='HPCM or compressai- registry ids')
    encoder.add_argument('--dataset', choices=['kodak'], required=True)
    decoder = commands.add_parser('decode')
    decoder.add_argument('--input', type=Path, required=True)
    decoder.add_argument('--output', type=Path, required=True)
    decoder.add_argument('--device', choices=['cuda', 'cpu'], required=True)
    args = parser.parse_args()
    if args.command == 'encode':
        encode(args.output, args.checkpoints, kodak())
    else:
        decode(args.input, args.output, args.device)


if __name__ == '__main__':
    main()
