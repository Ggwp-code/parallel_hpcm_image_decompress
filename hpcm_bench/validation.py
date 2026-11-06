"""Exact comparison of real decodes and preserved baseline artifacts."""

import json
from pathlib import Path

from .baseline import assert_step
from .protocol import sha256_file


def verify_baseline(root: Path):
    manifest = json.loads((root / 'docs/baseline-reference.json').read_text())
    for path, expected in manifest['sha256'].items():
        if sha256_file(root / path) != expected:
            raise RuntimeError(f'Preserved baseline was modified: {path}')


def verify_checkpoint(root: Path, checkpoint: Path):
    verify_baseline(root)
    expected = json.loads((root / 'results/baseline/report.json').read_text())['checkpoint_sha256']
    actual = sha256_file(checkpoint)
    if actual != expected:
        raise RuntimeError('Current checkpoint differs from the preserved baseline checkpoint')
    return actual


def decode_evidence(model, encoded):
    import torch
    original = model.decompress_symbols
    absent = object()
    previous = model.__dict__.get('decompress_symbols', absent)
    steps, latents = [], []

    def record(indexes, *args):
        symbols = original(indexes, *args)
        steps.append((symbols.detach().reshape(-1).cpu().int().clone(),
                      indexes.detach().reshape(-1).cpu().int().clone()))
        return symbols

    hook = model.g_s.register_forward_pre_hook(lambda _module, inputs: latents.append(inputs[0].detach().clone()))
    model.decompress_symbols = record
    try:
        with torch.inference_mode():
            reconstruction = model.decompress(encoded['strings'], encoded['shape'])['x_hat']
        if len(steps) != 12 or len(latents) != 1:
            raise RuntimeError(f'Incomplete real decode audit: {len(steps)} entropy calls, {len(latents)} synthesis calls')
        return {'steps': steps, 'latents': latents[0], 'reconstruction': reconstruction}
    finally:
        hook.remove()
        if previous is absent:
            model.__dict__.pop('decompress_symbols', None)
        else:
            model.decompress_symbols = previous


def assert_evidence(expected, actual):
    import torch
    if len(expected['steps']) != len(actual['steps']):
        raise RuntimeError('Decoder variants consumed different entropy step counts')
    for (symbols, indexes), (other_symbols, other_indexes) in zip(expected['steps'], actual['steps']):
        assert_step(symbols, other_symbols, indexes, other_indexes)
    if not torch.equal(expected['latents'], actual['latents']):
        raise RuntimeError('Decoder variant changed main latents')
    if not torch.equal(expected['reconstruction'], actual['reconstruction']):
        raise RuntimeError('Decoder variant changed reconstructed pixels')
