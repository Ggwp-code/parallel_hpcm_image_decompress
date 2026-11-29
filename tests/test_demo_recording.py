import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from PIL import Image

from hpcm_demo import recording


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, "JPEG")
    return buf.getvalue()


RACE = {"photo": {"stem": "a"}, "rungs": [{"id": "overlap", "img": "rungs/overlap.jpg", "file": "whole"}],
        "seams": [{"whole": "seams/w.png", "tiled": "seams/t.png"}]}
KODAK = {"runs": [{"workers": 2, "photos": [{"id": 1, "thumb": "kodak/thumb-01.jpg"}]}], "reference": {}}


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def session(self):
        return recording.new_session_dir(self.root)

    def race_files(self):
        return {"rungs/overlap.jpg": jpeg_bytes(), "seams/w.png": b"x", "seams/t.png": b"y"}

    def test_session_dir_refuses_existing(self):
        first = self.session()
        self.assertTrue(first.is_dir())
        with unittest.mock.patch.object(recording, "datetime") as dt:
            dt.now.return_value.strftime.return_value = first.name.removeprefix("demo-live-")
            with self.assertRaises(FileExistsError):
                recording.new_session_dir(self.root)

    def test_write_run_numbers_runs_and_rejects_unknown_kind(self):
        s = self.session()
        a = recording.write_run(s, "race", RACE, self.race_files(), {})
        b = recording.write_run(s, "kodak", KODAK, {}, {})
        self.assertEqual((a.name, b.name), ("run-01-race", "run-02-kodak"))
        self.assertTrue((a / "rungs/overlap.jpg").is_file())
        rec = json.loads((a / "recording.json").read_text())
        self.assertEqual((rec["version"], rec["kind"], rec["rungs"]), (2, "race", RACE["rungs"]))
        with self.assertRaises(ValueError):
            recording.write_run(s, "tiles", {}, {}, {})

    def test_load_session_orders_races_and_picks_latest_kodak(self):
        s = self.session()
        recording.write_run(s, "race", RACE, self.race_files(), {"gpu": "a", "gpu_power_limit_w": 129.33})
        recording.write_run(s, "kodak", KODAK, {}, {"gpu": "b"})
        recording.write_run(s, "race", {**RACE, "photo": {"stem": "z"}}, self.race_files(), {"gpu": "c", "gpu_power_limit_w": 130.45})
        recording.write_run(s, "kodak", {**KODAK, "reference": {"2": 1}}, {}, {"gpu": "d", "gpu_power_limit_w": 137.56})
        out = recording.load_session(s)
        self.assertEqual(out["version"], 2)
        self.assertEqual([r["photo"]["stem"] for r in out["races"]], ["a", "z"])
        self.assertEqual(out["races"][0]["rungs"][0]["img"], "run-01-race/rungs/overlap.jpg")
        self.assertEqual(out["races"][0]["seams"][0]["tiled"], "run-01-race/seams/t.png")
        self.assertEqual(out["races"][0]["rungs"][0]["file"], "whole")
        self.assertEqual(out["kodak"]["reference"], {"2": 1})
        self.assertEqual(out["kodak"]["runs"][0]["photos"][0]["thumb"], "run-04-kodak/kodak/thumb-01.jpg")
        self.assertEqual([r["meta"] for r in out["races"]], [
            {"gpu": "a", "gpu_power_limit_w": 129.33}, {"gpu": "c", "gpu_power_limit_w": 130.45},
        ])
        self.assertEqual(out["kodak"]["meta"], {"gpu": "d", "gpu_power_limit_w": 137.56})
        self.assertEqual(out["meta"], out["kodak"]["meta"])

    def test_load_session_without_kodak_has_no_key(self):
        s = self.session()
        recording.write_run(s, "race", RACE, self.race_files(), {})
        out = recording.load_session(s)
        self.assertNotIn("kodak", out)
        self.assertEqual(len(out["races"]), 1)

    def test_load_session_rejects_old_and_bad_versions(self):
        s = self.session()
        run = recording.write_run(s, "race", RACE, self.race_files(), {})
        rec = json.loads((run / "recording.json").read_text())
        rec["version"] = 1
        (run / "recording.json").write_text(json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "^recording version 1 is not supported by this page$"):
            recording.load_session(s)
        rec["version"] = 3
        (run / "recording.json").write_text(json.dumps(rec))
        with self.assertRaises(ValueError):
            recording.load_session(s)
        (run / "recording.json").write_text("{not json")
        with self.assertRaises(ValueError):
            recording.load_session(s)

    def test_export_inlines_everything_and_refuses_overwrite(self):
        s = self.session()
        recording.write_run(s, "race", RACE, self.race_files(), {})
        page = self.root / "page"
        page.mkdir()
        (page / "index.html").write_text(
            '<html><head><link rel="stylesheet" href="style.css"></head>'
            '<body><script src="app.js"></script></body></html>')
        (page / "app.js").write_text("console.log(1);")
        (page / "style.css").write_text("body{}")
        out = self.root / "demo.html"
        recording.export_html(s, {"n": 1}, page, out)
        html = out.read_text()
        for bad in ('src="app.js"', 'href="style.css"', "run-0"):
            self.assertNotIn(bad, html)
        self.assertIn("data:image/jpeg;base64,", html)
        self.assertIn("window.DEMO", html)
        with self.assertRaises(FileExistsError):
            recording.export_html(s, {"n": 1}, page, out)

    def _load_bad_thumb(self, value, link=None):
        s = self.session()
        data = {"rungs": [{"id": "overlap", "img": value}]}
        run = recording.write_run(s, "race", data, {}, {})
        if link:
            (run / "evil.jpg").symlink_to(link)
        return s

    def test_image_paths_are_confined_to_session(self):
        outside = self.root / "outside.jpg"
        outside.write_bytes(jpeg_bytes())
        for value, link in (("../../x.jpg", None), (str(outside), None), ("evil.jpg", outside)):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    recording.load_session(self._load_bad_thumb(value, link))
                self.setUp()  # fresh root: session names have 1 s resolution
                outside = self.root / "outside.jpg"
                outside.write_bytes(jpeg_bytes())

    def _page(self, index):
        page = self.root / "page"
        page.mkdir(exist_ok=True)
        (page / "index.html").write_text(index)
        (page / "app.js").write_text("1;")
        (page / "style.css").write_text("b{}")
        return page

    def test_export_escapes_embedded_json(self):
        s = self.session()
        recording.write_run(s, "race", RACE, self.race_files(), {})
        page = self._page(f"{recording.CSS_TAG}{recording.JS_TAG}")
        ev = {"a": "</script><!--<script>x"}
        html = recording.export_html(s, ev, page, self.root / "o.html").read_text()
        self.assertEqual(html.count("<script"), 1)
        blob = html.split("window.DEMO = ", 1)[1]
        demo, _ = json.JSONDecoder().raw_decode(blob)
        self.assertEqual(demo["evidence"], ev)

    def test_export_requires_exact_tags(self):
        s = self.session()
        recording.write_run(s, "race", RACE, self.race_files(), {})
        for index in (recording.JS_TAG, recording.CSS_TAG):
            page = self._page(index)
            with self.assertRaises(ValueError):
                recording.export_html(s, {}, page, self.root / "m.html")


if __name__ == "__main__":
    unittest.main()
