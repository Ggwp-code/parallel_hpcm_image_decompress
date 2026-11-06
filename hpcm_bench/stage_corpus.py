"""Capture actual HPCM symbol/index workloads from preserved photograph files."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from .baseline import load_model
from .bitstream import unpack_bitstream
from .protocol import sha256_file, verify_upstream
from .validation import decode_evidence, verify_baseline, verify_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def verify_working(root=ROOT):
    verify_baseline(root)
    for path, expected in json.loads((root / 'docs/overlap-reference.json').read_text())['sha256'].items():
        if sha256_file(root / path) != expected:
            raise RuntimeError(f'Preserved overlap implementation changed: {path}')


def load_native():
    name = 'stage_ans'
    if name not in sys.modules:
        paths = list((ROOT / '.runtime/stage-ans').glob('stage_ans*.so'))
        if len(paths) != 1:
            raise RuntimeError('Build the stage_ans native backend before this integration run')
        spec = importlib.util.spec_from_file_location(name, paths[0])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def reference_ans():
    name = 'src.entropy_models.unbounded_ans'
    if name not in sys.modules:
        path = next((ROOT / '.runtime/hpcm-native').glob('unbounded_ans*.so'))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def load_corpus():
    verify_working()
    manifest = json.loads((ROOT / 'docs/hpcm-stage-manifest.json').read_text())
    for item in [manifest['tables'], *manifest['images']]:
        if sha256_file(ROOT / item['path']) != item['sha256']:
            raise RuntimeError(f"Captured real workload changed: {item['path']}")
    for item in manifest['images']:
        if sha256_file(ROOT / item['source_file']) != item['source_sha256']:
            raise RuntimeError(f"Original real bitstream changed: {item['source_file']}")
    return manifest


def main():
    import numpy as np
    import torch
    verify_working()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = ROOT / 'checkpoints/hpcm-base-mse-0.0067.pth.tar'
    digest = verify_checkpoint(ROOT, checkpoint)
    model = load_model(ROOT / 'third_party/lic-hpcm', checkpoint, ROOT / '.runtime/hpcm-native')
    output = ROOT / 'data/hpcm-stages-v1'
    output.mkdir(parents=True, exist_ok=True)

    def save_checked(path, arrays):
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                    raise RuntimeError(f'Existing captured workload differs: {path}')
        else:
            np.savez_compressed(path, **arrays)
        return {'path': str(path.relative_to(ROOT)), 'sha256': sha256_file(path)}

    tables = {}
    for short, kind in [('y', 'y'), ('z', 'z')]:
        for label, attribute in [('cdf', f'quantized_cdf_{kind}'), ('lengths', f'cdf_length_{kind}'), ('offsets', f'offset_{kind}')]:
            tables[f'{short}_{label}'] = getattr(model, attribute).detach().cpu().numpy().astype(np.int32, copy=True)
    table_record = save_checked(output / 'tables.npz', tables)
    old_run = json.loads((ROOT / 'results/overlap-kodak-v1/report.json').read_text())
    manifest = {'source_commit': verify_upstream(ROOT / 'third_party/lic-hpcm'), 'checkpoint_sha256': digest,
                'origin': 'actual residuals and indices from preserved real-photograph rANS files', 'tables': table_record, 'images': []}
    for item in old_run['images']:
        source = ROOT / 'results/overlap-kodak-v1' / item['file']
        if sha256_file(source) != item['file_sha256']:
            raise RuntimeError(f'Original compressed file changed: {source}')
        evidence = decode_evidence(model, unpack_bitstream(source.read_bytes(), digest))
        arrays, sizes, tails = {}, [], []
        for index, (symbols, indexes) in enumerate(evidence['steps']):
            symbols, indexes = symbols.numpy().copy(), indexes.numpy().copy()
            arrays[f'symbols_{index:02d}'] = symbols
            arrays[f'indexes_{index:02d}'] = indexes
            kind = 'z' if index == 0 else 'y'
            shifted = symbols.astype(np.int64) - tables[f'{kind}_offsets'][indexes]
            maximum = tables[f'{kind}_lengths'][indexes] - 2
            sizes.append(int(symbols.size))
            tails.append(int(np.count_nonzero((shifted < 0) | (shifted >= maximum))))
        record = save_checked(output / f"kodim{item['id']:02d}.npz", arrays)
        record.update({'id': item['id'], 'split': item['split'], 'image': item['image'], 'image_sha256': item['sha256'],
                       'source_file': str(source.relative_to(ROOT)), 'source_sha256': item['file_sha256'],
                       'hw': item['original_hw'], 'stage_sizes': sizes, 'bypass_symbols': tails})
        manifest['images'].append(record)
        print(f"Captured real photograph {item['id']:02d}: {sum(sizes)} symbols, {sum(tails)} bypass symbols", flush=True)
    target = ROOT / 'docs/hpcm-stage-manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise RuntimeError('Existing corpus manifest differs; do not overwrite it')
    target.write_text(json.dumps(manifest, indent=2) + '\n')
    verify_working()
    print(f'Captured {len(manifest["images"])} actual photograph stage workloads')


if __name__ == '__main__':
    main()
