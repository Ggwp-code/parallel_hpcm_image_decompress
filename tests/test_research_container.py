import unittest
from hpcm_research.container import pack, unpack


class ResearchContainerTests(unittest.TestCase):
    def test_geometry_digest_payload_integrity_and_exact_lengths(self):
        digest = 'ab' * 32
        blob = pack([b'main fixture', b'hyper fixture'], (65, 129), (128, 192), (2, 3), digest)
        self.assertEqual(unpack(blob, digest)['strings'], [b'main fixture', b'hyper fixture'])
        for changed in (blob[:-1], blob + b'x', blob[:-1] + bytes([blob[-1] ^ 1])):
            with self.assertRaises(ValueError):
                unpack(changed, digest)
        with self.assertRaises(ValueError):
            unpack(blob, 'cd' * 32)
        for geometry in ((65, 192), (128, 128), (256, 192)):
            with self.assertRaises(ValueError):
                pack([b'a', b'b'], (65, 129), geometry, (2, 3), digest)
        with self.assertRaises(ValueError):
            pack([b'a', b''], (65, 129), (128, 192), (2, 3), digest)
