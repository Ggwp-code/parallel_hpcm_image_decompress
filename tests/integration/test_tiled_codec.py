"""Tiled codec on real native-resolution photographs: saved files, exact per-tile evidence, stitched exactness."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from hpcm_bench.validation import assert_evidence
from hpcm_parallel.scheduler import ParallelDecoder
from hpcm_parallel.tiles import decode_tiled, encode_tiled, tile_grid, unpack_tiled
from hpcm_research.session import ResearchHpcmSession

ROOT = Path(__file__).resolve().parents[2]


def photos():
    chosen = []
    for manifest in ('docs/clic2020-native-manifest.json', 'data/tecnick-research/manifest.json'):
        chosen += json.loads((ROOT / manifest).read_text())['images'][:2]
    return chosen


def load(item):
    path = ROOT / item['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise RuntimeError(f'Photograph digest mismatch: {path}')
    with Image.open(path) as photograph:
        array = np.array(photograph.convert('RGB'), copy=True)
    if list(array.shape[:2]) != item['hw']:
        raise RuntimeError(f'Unexpected resolution: {path}')
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255


class TiledCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = ResearchHpcmSession('hpcm-base-mse-0.0067')
        cls.decoder = ParallelDecoder(cls.session, 4)

    def test_tiled_decode_matches_per_tile_references(self):
        for item in photos():
            image = load(item)
            for tile in (512, 256):
                with self.subTest(image=item['path'], tile=tile), tempfile.TemporaryDirectory() as directory:
                    saved = Path(directory) / 'photo.hpcmt'
                    saved.write_bytes(encode_tiled(self.session, image, tile))
                    blob = saved.read_bytes()
                    parsed = unpack_tiled(blob, self.session.checkpoint_sha256)
                    grid = tile_grid(*image.shape[-2:], tile)
                    references = [self.session.decode(t, audit=True) for t in parsed['tiles']]
                    expected = torch.zeros_like(image[:, :, :, :]).to(references[0].image.dtype)
                    for (top, left, h, w), ref in zip(grid, references):
                        expected[..., top:top + h, left:left + w] = ref.image
                    decoded = decode_tiled(self.decoder, blob, audit=True)
                    self.assertEqual(decoded['image'].shape, image.shape)
                    for result, ref in zip(decoded['tiles'], references):
                        assert_evidence(ref.evidence, result['evidence'])
                    self.assertTrue(torch.equal(decoded['image'], expected))
                    lock = decode_tiled(self.decoder, blob, lockstep=4)
                    self.assertTrue(torch.equal(lock['image'], expected), f"lockstep4 {item['path']} tile={tile}")

    def test_other_checkpoint_rejected_before_decoding(self):
        other = ResearchHpcmSession('hpcm-base-mse-0.0035')
        self.assertNotEqual(other.checkpoint_sha256, self.session.checkpoint_sha256)
        blob = encode_tiled(other, load(photos()[0]), 512)
        with self.assertRaises(ValueError):
            decode_tiled(self.decoder, blob)


if __name__ == '__main__':
    unittest.main()
