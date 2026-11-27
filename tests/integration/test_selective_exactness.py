"""Real-file boundary proof for the development-only synthesis experiment."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import audit_roundtrip, pad_image
from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.protocol import sha256_file
from hpcm_bench.validation import assert_evidence, verify_checkpoint
from hpcm_codec import CodecSession
from scripts.probe_synthesis_fp16 import HalfSynthesis, assert_entropy_equal, synthesis_module

ROOT = Path(__file__).resolve().parents[2]


class SelectiveExactnessIntegrationTests(unittest.TestCase):
    def test_full_kodak_actual_synthesis_perturbations_preserve_entropy(self):
        session = CodecSession()
        verify_checkpoint(ROOT, session.paths.checkpoint)
        items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        self.assertEqual([item['id'] for item in items], list(range(1, 25)))
        exact = session.model.g_s
        half = HalfSynthesis(exact).eval()
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            for item in items:
                with self.subTest(image=item['path']):
                    path = ROOT / item['path']
                    self.assertEqual(sha256_file(path), item['sha256'])
                    with Image.open(path) as image:
                        array = np.array(image.convert('RGB'), copy=True)
                    original = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
                    self.assertEqual(list(original.shape[-2:]), item['hw'])
                    encoded, audit = audit_roundtrip(session.model, pad_image(original))
                    self.assertEqual(audit['entropy_calls'], 12)
                    saved = Path(directory) / f"kodim{item['id']:02d}.hpcm"
                    session.encode_file(path, saved)
                    blob = saved.read_bytes()
                    actual_file = unpack_bitstream(blob, session.checkpoint_sha256)
                    self.assertEqual(actual_file['strings'], encoded['strings'])
                    self.assertEqual(tuple(actual_file['shape']), tuple(encoded['shape']))
                    reference = session.decode(blob, backend='upstream', audit=True)
                    for backend in ('native-serial', 'native-overlap'):
                        assert_evidence(reference.evidence, session.decode(blob, backend=backend, audit=True).evidence)
                    # Perturb real synthesis, after genuine native entropy decoding.
                    hook = exact.register_forward_hook(lambda _module, _inputs, output: output + 0.01)
                    try:
                        perturbed = session.decode(blob, backend='native-overlap', audit=True)
                    finally:
                        hook.remove()
                    assert_entropy_equal(reference.evidence, perturbed.evidence)
                    self.assertFalse(torch.equal(reference.image, perturbed.image))
                    # Unclamped exact synthesis can be outside [0,1], so validate
                    # against the actual synthesis operation, not a pixel shortcut.
                    expected = (exact(reference.evidence['latents']) + 0.01).clamp(0, 1)
                    self.assertTrue(torch.equal(expected, perturbed.evidence['reconstruction']))
                    with synthesis_module(session.model, half):
                        reduced = session.decode(blob, backend='native-overlap', audit=True)
                    assert_entropy_equal(reference.evidence, reduced.evidence)
                    self.assertTrue(torch.isfinite(half(reference.evidence['latents'])).all())
                    self.assertFalse(torch.equal(reference.image, reduced.image))
                    self.assertIs(session.model.g_s, exact)
                    assert_evidence(reference.evidence, session.decode(blob, backend='native-overlap', audit=True).evidence)
        verify_checkpoint(ROOT, session.paths.checkpoint)


if __name__ == '__main__':
    unittest.main()
