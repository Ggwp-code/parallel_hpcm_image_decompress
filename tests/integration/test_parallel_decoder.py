"""The re-entrant batch decoder must reproduce native-overlap on real saved Kodak files."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from hpcm_bench.validation import assert_evidence
from hpcm_bench.variants import decoder_variant
from hpcm_parallel.decoder import decode_batch
from hpcm_research.session import ResearchHpcmSession

ROOT = Path(__file__).resolve().parents[2]


class ParallelDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        assert [item['id'] for item in cls.items] == list(range(1, 25))
        cls.session = ResearchHpcmSession('hpcm-base-mse-0.0067')
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.blobs = []
        for item in cls.items:
            saved = Path(directory.name) / f"kodak-{item['id']}.hpcm"
            cls.session.encode_file(ROOT / item['path'], saved)
            cls.blobs.append(saved.read_bytes())

    def test_single_item_matches_native_overlap_on_full_kodak(self):
        for item, blob in zip(self.items, self.blobs):
            with self.subTest(image=item['path']):
                expected = self.session.decode(blob, audit=True)
                timeline = []
                actual = decode_batch(self.session, [blob], audit=True, timeline=timeline)[0]
                assert_evidence(expected.evidence, actual['evidence'])
                self.assertTrue(torch.equal(expected.image, actual['image']))
                self.assertEqual(tuple(actual['image'].shape[-2:]), tuple(item['hw']))
                self.assertEqual({phase for phase, *_ in timeline}, {'hyper', 'prior', 'rans', 'synthesis'})
                self.assertEqual(sum(phase == 'rans' for phase, *_ in timeline), 12)
                self.assertTrue(all(index == 0 and start <= end for _, index, start, end in timeline))

    def test_rejects_mixed_shapes(self):
        landscape = next(b for i, b in zip(self.items, self.blobs) if i['hw'] == [512, 768])
        portrait = next(b for i, b in zip(self.items, self.blobs) if i['hw'] == [768, 512])
        with self.assertRaises(ValueError):
            decode_batch(self.session, [landscape, portrait])

    def test_refuses_while_session_patch_active(self):
        with decoder_variant(self.session.model, 'fusion-overlap'):
            with self.assertRaises(RuntimeError):
                decode_batch(self.session, [self.blobs[0]])


if __name__ == '__main__':
    unittest.main()
