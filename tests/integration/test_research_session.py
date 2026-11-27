"""Multi-checkpoint research loading must preserve the original fixed codec."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.baseline import audit_roundtrip, pad_image
from hpcm_bench.validation import assert_evidence
from hpcm_codec import CodecSession
from hpcm_research.session import REGISTRY, ResearchHpcmSession
from hpcm_research.synthesis import VARIANTS

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ('upstream', 'native-serial', 'native-overlap')


def kodak():
    items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
    assert [item['id'] for item in items] == list(range(1, 25))
    return items


class ResearchHpcmSessionTests(unittest.TestCase):
    def test_fixed_checkpoint_research_session_matches_public_codec_on_full_kodak(self):
        reference = CodecSession()
        research = ResearchHpcmSession('hpcm-base-mse-0.0067')
        self.assertEqual(research.checkpoint_sha256, reference.checkpoint_sha256)
        with tempfile.TemporaryDirectory() as directory:
            for item in kodak():
                with self.subTest(image=item['path']):
                    original = Path(directory) / f"original-{item['id']}.hpcm"
                    candidate = Path(directory) / f"research-{item['id']}.hpcm"
                    reference.encode_file(ROOT / item['path'], original)
                    research.encode_file(ROOT / item['path'], candidate)
                    self.assertEqual(original.read_bytes(), candidate.read_bytes())
                    blob = candidate.read_bytes()
                    expected = reference.decode(blob, backend='upstream', audit=True)
                    for backend in BACKENDS:
                        actual = research.decode(blob, backend=backend, audit=True)
                        assert_evidence(expected.evidence, actual.evidence)

    def test_registry_rejects_unknown_changed_and_unsupported_checkpoints(self):
        with self.assertRaisesRegex(ValueError, 'registry'):
            ResearchHpcmSession('not-a-released-checkpoint')
        registry = json.loads(REGISTRY.read_text())
        entry = next(e for e in registry['checkpoints'] if e['id'] == 'hpcm-base-mse-0.0067')
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / 'registry.json'
            for field, value, message in (('sha256', '0' * 64, 'digest'), ('architecture', 'UnknownModel', 'architecture')):
                changed.write_text(json.dumps({'checkpoints': [{**entry, field: value}]}))
                with self.assertRaisesRegex(ValueError, message):
                    ResearchHpcmSession('hpcm-base-mse-0.0067', registry=changed)

    def test_other_released_checkpoints_decode_real_kodak_files_exactly(self):
        # A different checkpoint takes the model-reload branch; state-dict loading alone proves nothing.
        # HPCM_RESEARCH_CHECKPOINTS=ready widens this to every ready registry entry (slow).
        chosen = os.environ.get('HPCM_RESEARCH_CHECKPOINTS', 'hpcm-base-mse-0.0035')
        if chosen == 'ready':
            ids = [e['id'] for e in json.loads(REGISTRY.read_text())['checkpoints']
                   if e['status'] == 'ready' and e['scope'] == 'core' and e['id'] != 'hpcm-base-mse-0.0067']
        else:
            ids = chosen.split(',')
        self.assertTrue(ids)
        baseline = CodecSession()
        for checkpoint_id in ids:
            research = ResearchHpcmSession(checkpoint_id)
            self.assertNotEqual(research.checkpoint_sha256, baseline.checkpoint_sha256)
            rates, qualities = [], []
            with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
                for item in kodak():
                    with self.subTest(checkpoint=checkpoint_id, image=item['path']):
                        with Image.open(ROOT / item['path']) as photograph:
                            array = np.array(photograph.convert('RGB'), copy=True)
                        image = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
                        encoded, audit = audit_roundtrip(research.model, pad_image(image))
                        self.assertTrue(all(value for key, value in audit.items() if key.startswith('exact')))
                        saved = Path(directory) / f"rate-{item['id']}.hpcm"
                        research.encode_file(ROOT / item['path'], saved)
                        blob = saved.read_bytes()
                        with self.assertRaises(ValueError):
                            baseline.decode(blob)  # the file names its own checkpoint
                        expected = research.decode(blob, backend='upstream', audit=True)
                        self.assertEqual(sum(map(len, encoded['strings'])) + 112, len(blob))
                        for backend in BACKENDS[1:]:
                            assert_evidence(expected.evidence, research.decode(blob, backend=backend, audit=True).evidence)
                        mse = (image - expected.image.clamp(0, 1)).square().mean().item()
                        self.assertLess(mse, 1e-2)  # above 20 dB: these weights really reconstruct the photograph
                        rates.append(8 * len(blob) / (image.shape[-2] * image.shape[-1]))
                        qualities.append(-10 * math.log10(mse))
            if rates:
                print(f'{checkpoint_id}: {len(rates)} images, mean {sum(rates) / len(rates):.4f} bpp, '
                      f'mean {sum(qualities) / len(qualities):.3f} dB RGB PSNR (float, complete file)', flush=True)
            del research
            torch.cuda.empty_cache()

    def test_synthesis_variants_keep_entropy_exact_on_full_kodak(self):
        for checkpoint_id in ('hpcm-base-mse-0.0067', 'hpcm-large-mse-0.0067'):
            research = ResearchHpcmSession(checkpoint_id)
            with self.assertRaisesRegex(ValueError, 'synthesis'):
                research.decode(b'', synthesis='unknown')
            calls = {}
            with tempfile.TemporaryDirectory() as directory:
                for item in kodak():
                    with self.subTest(checkpoint=checkpoint_id, image=item['path']):
                        saved = Path(directory) / f"synthesis-{item['id']}.hpcm"
                        research.encode_file(ROOT / item['path'], saved)
                        blob = saved.read_bytes()
                        expected = research.decode(blob, backend='upstream', audit=True)
                        with self.assertRaisesRegex(ValueError, 'upstream'):
                            research.decode(blob, backend='upstream', synthesis='fp16')
                        for name in VARIANTS:
                            if name not in calls:
                                research.decode(blob, synthesis=name)  # creates the copy
                                module = research._synthesis[name]
                                module.calls = calls[name] = 0
                                module.register_forward_hook(lambda module, *_: setattr(module, 'calls', module.calls + 1))
                            actual = research.decode(blob, audit=True, synthesis=name)
                            self.assertEqual(len(actual.evidence['steps']), 12)
                            for left, right in zip(expected.evidence['steps'], actual.evidence['steps']):
                                for original, candidate in zip(left, right):
                                    self.assertTrue(torch.equal(original, candidate))
                            self.assertTrue(torch.equal(expected.evidence['latents'], actual.evidence['latents']))
                            self.assertTrue(torch.isfinite(actual.image).all())
                            drift = (actual.image.clamp(0, 1) - expected.image.clamp(0, 1)).abs().max().item()
                            calls[name] += 1  # the copy really ran, exactly once; pixels may still coincide
                            self.assertEqual(research._synthesis[name].calls, calls[name])
                            self.assertLess(drift, 2 / 255)
                        # The exact module is restored after every variant.
                        assert_evidence(expected.evidence, research.decode(blob, audit=True).evidence)
            del research
            torch.cuda.empty_cache()
