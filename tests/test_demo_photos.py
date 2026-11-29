import tempfile
import unittest
from pathlib import Path

from PIL import Image

from hpcm_demo import photos


class PhotosTest(unittest.TestCase):
    def test_catalog_sizes(self):
        self.assertEqual([len(photos.catalog(d)) for d in ("clic", "tecnick", "kodak")], [41, 100, 24])

    def test_check_rejects_changed_file(self):
        item = photos.catalog("kodak")[0]
        self.assertEqual(photos.check(item), photos.ROOT / item["path"])
        with tempfile.TemporaryDirectory() as tmp:
            data = bytearray((photos.ROOT / item["path"]).read_bytes())
            data[-10] ^= 1
            bad = Path(tmp) / "x.png"
            bad.write_bytes(data)
            with self.assertRaises(ValueError):
                photos.check({**item, "path": str(bad)})
            with self.assertRaises(ValueError):
                photos.check({**item, "path": str(Path(tmp) / "missing.png")})

    def test_thumbnail_is_cached_and_small(self):
        item = photos.catalog("kodak")[0]
        with tempfile.TemporaryDirectory() as tmp:
            t = photos.thumbnail(item, Path(tmp) / "kodak")
            self.assertEqual(max(Image.open(t).size), 160)
            mtime = t.stat().st_mtime_ns
            self.assertEqual(photos.thumbnail(item, Path(tmp) / "kodak"), t)
            self.assertEqual(t.stat().st_mtime_ns, mtime)


if __name__ == "__main__":
    unittest.main()
