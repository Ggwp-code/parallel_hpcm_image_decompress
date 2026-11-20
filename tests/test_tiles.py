import struct
import unittest

import numpy as np

from hpcm_parallel.tiles import MAGIC, pack_tiled, tile_grid, unpack_tiled


def raw(h, w, tile, lengths, body=b'', magic=MAGIC):
    return magic + struct.pack('>4I', h, w, tile, len(lengths)) + struct.pack(f'>{len(lengths)}Q', *lengths) + body


class TileGridTest(unittest.TestCase):
    def test_covers_every_pixel_once(self):
        for h, w, t in [(1365, 2048, 512), (1200, 1200, 256), (300, 200, 512), (513, 257, 256), (2048, 1365, 256)]:
            seen = np.zeros((h, w), np.int32)
            for top, left, th, tw in tile_grid(h, w, t):
                seen[top:top + th, left:left + tw] += 1
            self.assertTrue((seen == 1).all(), (h, w, t))
        self.assertEqual(tile_grid(300, 200, 512), [(0, 0, 300, 200)])
        self.assertEqual(tile_grid(513, 257, 256)[-1], (512, 256, 1, 1))


class UnpackTiledTest(unittest.TestCase):
    def test_round_trip_structure(self):
        tiles = [b'a' * 3, b'b' * 5, b'c' * 2, b'd' * 7]
        out = unpack_tiled(pack_tiled(300, 400, 256, tiles), None)
        self.assertEqual(out, {'height': 300, 'width': 400, 'tile': 256, 'tiles': tiles})

    def test_rejects_malformed(self):
        good = raw(10, 10, 16, [3], b'abc')
        self.assertEqual(unpack_tiled(good, None)['tiles'], [b'abc'])
        bad = {
            'magic': raw(10, 10, 16, [3], b'abc', magic=b'HPCMT002'),
            'short header': good[:10],
            'truncated lengths': good[:8 + 16 + 4],
            'n mismatch': raw(10, 10, 4, [3], b'abc'),
            'overrun': raw(10, 10, 16, [4], b'abc'),
            'trailing': raw(10, 10, 16, [3], b'abcd'),
            'zero length': raw(10, 10, 16, [0], b''),
        }
        for name, blob in bad.items():
            with self.assertRaises(ValueError, msg=name):
                unpack_tiled(blob, None)

    def test_huge_dims_rejected_quickly(self):
        with self.assertRaises(ValueError):
            unpack_tiled(raw(2**32 - 1, 2**32 - 1, 1, [1], b'x'), None)

    def test_checkpoint_checked_per_tile(self):
        with self.assertRaises(ValueError):
            unpack_tiled(pack_tiled(10, 10, 16, [b'not an hpcm container' * 10]), '00' * 32)


if __name__ == '__main__':
    unittest.main()
