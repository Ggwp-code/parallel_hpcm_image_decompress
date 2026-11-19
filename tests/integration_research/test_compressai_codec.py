"""Real-photograph integration for the CompressAI second family.

Run with the research interpreter; a missing CompressAI, CUDA or checkpoint fails:
  .runtime/research-venv/bin/python -m unittest discover -s tests/integration_research -v
"""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_research.compressai_codec import REGISTRY, CompressaiSession
from hpcm_research.container import unpack
from hpcm_research.synthesis import VARIANTS

ROOT = Path(__file__).resolve().parents[2]
ENTROPY = ('indexes', 'symbols', 'hyper')


class CompressaiCodecTests(unittest.TestCase):
    def test_registry_rejects_unknown_and_changed_checkpoints(self):
        with self.assertRaisesRegex(ValueError, 'registry'):
            CompressaiSession('not-a-released-checkpoint')
        entry = json.loads(REGISTRY.read_text())['checkpoints'][0]
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / 'registry.json'
            changed.write_text(json.dumps({'checkpoints': [{**entry, 'sha256': '0' * 64}]}))
            with self.assertRaisesRegex(ValueError, 'digest'):
                CompressaiSession(entry['id'], registry=changed)

    def test_real_kodak_files_decode_exactly_and_variants_keep_entropy(self):
        # Default: the smallest and one larger (N, M) configuration. HPCM_RESEARCH_COMPRESSAI=ready runs all.
        chosen = os.environ.get('HPCM_RESEARCH_COMPRESSAI', 'compressai-hyperprior-mse-1,compressai-hyperprior-mse-6')
        ids = ([e['id'] for e in json.loads(REGISTRY.read_text())['checkpoints'] if e['status'] == 'ready']
               if chosen == 'ready' else chosen.split(','))
        items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        self.assertEqual([item['id'] for item in items], list(range(1, 25)))
        self.assertTrue(ids)
        previous = None
        for checkpoint_id in ids:
            session = CompressaiSession(checkpoint_id)
            rates, qualities = [], []
            with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
                for item in items:
                    with self.subTest(checkpoint=checkpoint_id, image=item['path']):
                        saved = Path(directory) / f"kodim{item['id']}.licr"
                        encoder = session.encode_file(ROOT / item['path'], saved)['evidence']
                        blob = saved.read_bytes()
                        exact = session.decode(blob, audit=True)
                        for key in ENTROPY:
                            self.assertTrue(torch.equal(encoder[key], exact.evidence[key]), key)
                        # The library's own decoder must give the same pixels from the same file.
                        main, hyper = unpack(blob, session.checkpoint_sha256)['strings']
                        library = session.model.decompress([[main], [hyper]], exact.evidence['hyper'].shape[-2:])['x_hat']
                        self.assertTrue(torch.equal(library, exact.evidence['reconstruction']))
                        for damaged in (blob[:-1], blob[:-1] + bytes([blob[-1] ^ 1])):
                            with self.assertRaises(ValueError):
                                session.decode(damaged)  # a truncated or altered real file never reaches the coder
                        if previous is not None:
                            with self.assertRaises(ValueError):
                                previous.decode(blob)  # the file names its own checkpoint
                        for name in VARIANTS:
                            actual = session.decode(blob, audit=True, synthesis=name)
                            for key in (*ENTROPY, 'latents'):
                                self.assertTrue(torch.equal(exact.evidence[key], actual.evidence[key]), key)
                            self.assertTrue(torch.isfinite(actual.image).all())
                            self.assertLess((actual.image - exact.image).abs().max().item(), 2 / 255)
                        self.assertTrue(torch.equal(session.decode(blob).image, exact.image))
                        with Image.open(ROOT / item['path']) as photograph:
                            array = np.array(photograph.convert('RGB'), copy=True)
                        image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
                        mse = (image - exact.image).square().mean().item()
                        self.assertLess(mse, 1e-2)  # above 20 dB: these weights really reconstruct the photograph
                        rates.append(8 * len(blob) / (image.shape[-2] * image.shape[-1]))
                        qualities.append(-10 * math.log10(mse))
            if rates:
                print(f'{checkpoint_id}: {len(rates)} images, mean {sum(rates) / len(rates):.4f} bpp, '
                      f'mean {sum(qualities) / len(qualities):.3f} dB RGB PSNR (float, complete file)', flush=True)
            previous = session
