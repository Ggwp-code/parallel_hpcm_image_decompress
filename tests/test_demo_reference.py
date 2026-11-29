import json
import tempfile
import unittest
from pathlib import Path

from hpcm_demo import reference

RESULTS = Path(__file__).resolve().parent.parent / "results"
CLIC = json.loads((RESULTS.parent / "docs/clic2020-native-manifest.json").read_text())["images"]


class ReferenceTest(unittest.TestCase):
    def test_photo_ticks_from_real_campaign(self):
        valid = [d for d in RESULTS.glob("tiled-clic-20261127-*")
                 if (d / "report.json").is_file() and not (d / "aborted.json").exists()]
        self.assertTrue((RESULTS / "tiled-clic-20261127-s1/aborted.json").is_file())
        ticks = reference.photo_ticks("clic", CLIC[0]["path"], RESULTS)
        for rung in ("overlap", "tiles512-4"):
            t = ticks[rung]
            self.assertLessEqual(t["min_ms"], t["median_ms"])
            self.assertLessEqual(t["median_ms"], t["max_ms"])
            self.assertEqual(t["processes"], len(valid))
        self.assertEqual(reference.photo_ticks("clic", "data/nope.png", RESULTS), {})

    def test_medians_across_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n, ms in (("a", 10.0), ("b", 30.0), ("c", 20.0)):
                d = Path(tmp) / f"tiled-x-20261127-{n}"
                d.mkdir()
                rep = {"photos": {"0.0067": [{"image": "p.png", "timing": {"median_ms": {"whole": ms}}}]}}
                (d / "report.json").write_text(json.dumps(rep))
            (Path(tmp) / "tiled-x-20261127-c/aborted.json").write_text("{}")
            t = reference.photo_ticks("x", "p.png", tmp)
            self.assertEqual(t, {"overlap": {"median_ms": 20.0, "min_ms": 10.0, "max_ms": 30.0, "processes": 2}})

    def test_kodak_ticks_none_is_empty(self):
        self.assertEqual(reference.kodak_ticks(None), {})

    def test_kodak_ticks_reads_reporting_split(self):
        r = {"median": 1.2, "min": 1.1, "max": 1.3}
        agg = {"splits": {"reporting": {"variants": {"threads-2": {"speedup_vs_serial": r}, "threads-3": {"exact": False}}}}}
        self.assertEqual(reference.kodak_ticks(agg), {"2": r})


if __name__ == "__main__":
    unittest.main()
