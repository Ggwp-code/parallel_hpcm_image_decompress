"""Live-demo measurements on the real Kodak and CLIC photographs: saved files, native decode, exact comparison."""
import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from hpcm_demo.measure import CHECKPOINT, TILE, WORKERS, measure_race, measure_tiles, meta, prepare
from hpcm_demo.recording import load_session, write_run
from hpcm_parallel.scheduler import ParallelDecoder
from hpcm_parallel.tiles import tile_grid
from hpcm_research.session import ResearchHpcmSession


class DemoLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.session = ResearchHpcmSession(CHECKPOINT)
        cls.decoder = ParallelDecoder(cls.session, WORKERS)
        cls.prepared = prepare(cls.session, cls.decoder, cls.dir / 'files')
        cls.race, cls.race_files = measure_race(cls.session, cls.decoder, cls.prepared['kodak'])
        cls.tiles, cls.tile_files = measure_tiles(cls.session, cls.decoder, cls.prepared['clic'])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_race_is_exact_and_times_are_consistent(self):
        race = self.race
        self.assertEqual(race['identical'], 24)
        self.assertEqual(len(race['photos']), 24)
        tol = 1.0
        for p in race['photos']:
            self.assertTrue(p['identical'])
            self.assertIn(p['worker'], range(WORKERS))
            for (s, e), wall in ((p['serial'], race['serial_wall_ms']), (p['parallel'], race['parallel_wall_ms'])):
                self.assertTrue(0 <= s <= e <= wall + tol, (s, e, wall))
            self.assertTrue(self.race_files[p['thumb']] and self.race_files[p['diff']])
            with Image.open(io.BytesIO(self.race_files[p['diff']])) as diff:
                self.assertTrue(all(lo == hi == 0 for lo, hi in diff.convert('RGB').getextrema()), p['diff'])
        thumbs = [k for k in self.race_files if k.startswith('race/thumb-')]
        diffs = [k for k in self.race_files if k.startswith('race/diff-')]
        self.assertEqual((len(thumbs), len(diffs)), (24, 24))
        self.assertTrue(race['phases'])
        for phase, idx, worker, s, e in race['phases']:
            self.assertIn(worker, range(WORKERS))
            self.assertTrue(0 <= s <= e <= race['parallel_wall_ms'] + tol, (phase, s, e))

    def test_tiles_cover_the_photo_and_match_the_grid(self):
        data, clic = self.tiles, self.prepared['clic']
        whole, tiled = data['whole'], data['tiled']
        H, W = clic['hw']
        self.assertTrue(tiled['shape_ok'])
        self.assertEqual(len(tiled['tiles']), len(tile_grid(H, W, TILE)))
        for t in tiled['tiles']:
            self.assertTrue(0 <= t['start_ms'] <= t['end_ms'] <= tiled['wall_ms'] + 1.0, t)
            self.assertIn(t['worker'], range(WORKERS))
        self.assertEqual(whole['bytes'], len(clic['whole_blob']))
        self.assertEqual(tiled['bytes'], len(clic['tiled_blob']))
        self.assertGreaterEqual(len(data['seams']), 1)
        for seam in data['seams']:
            for key in ('whole', 'tiled'):
                with Image.open(io.BytesIO(self.tile_files[seam[key]])) as im:
                    im.load()
                    self.assertEqual(im.size, (seam['size'], seam['size']))

    def test_recording_round_trip(self):
        session_dir = self.dir / 'session'
        session_dir.mkdir()
        m = meta(self.session)
        write_run(session_dir, 'race', self.race, self.race_files, m)
        write_run(session_dir, 'tiles', self.tiles, self.tile_files, m)
        loaded = load_session(session_dir)
        self.assertEqual(loaded['version'], 1)
        self.assertIn('race', loaded)
        self.assertIn('tiles', loaded)
        self.assertEqual(loaded['race']['identical'], 24)
        self.assertTrue((session_dir / loaded['race']['photos'][0]['thumb']).is_file())


if __name__ == '__main__':
    unittest.main()
