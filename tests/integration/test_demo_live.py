"""Decoder-ladder measurements on a real CLIC photograph and the Kodak set: saved files, native decode, exact comparison."""
from pathlib import Path
import itertools
import tempfile
import threading
import unittest
from unittest import mock

import torch

from hpcm_demo import ladder, photos
from hpcm_parallel import scheduler
from hpcm_parallel.scheduler import ParallelDecoder
from hpcm_parallel.tiles import tile_grid
from hpcm_research.session import ResearchHpcmSession

IDS = [r[0] for r in ladder.RUNGS]
session = decoders = tmp = prepared = None


def setUpModule():
    global session, decoders, tmp, prepared
    tmp = tempfile.TemporaryDirectory()
    session = ResearchHpcmSession(ladder.CHECKPOINT)
    decoders = {1: ParallelDecoder(session, 1), 4: ParallelDecoder(session, 4)}
    stem = photos.catalog('clic')[0]['stem']
    prepared = ladder.prepare_photo(session, 'clic', stem, Path(tmp.name) / 'files', lambda *a: None)


def tearDownModule():
    tmp.cleanup()


class DemoLiveTests(unittest.TestCase):
    def test_race_all_rungs_on_real_clic_photo(self):
        emitted = []
        data, files = ladder.race(session, decoders, prepared, IDS, {}, lambda *a: None, emitted.append)
        rungs = {r['id']: r for r in data['rungs']}
        self.assertEqual(list(rungs), IDS)
        self.assertEqual(emitted, data['rungs'])
        H, W = prepared['original'].shape[-2:]
        for r in rungs.values():
            self.assertNotIn('error', r)
            self.assertGreater(r['ms'], 0)
            self.assertTrue(files[r['img']])
        for rid in ('native', 'overlap', 'tiles512-4', 'tiles256-4'):
            self.assertTrue(rungs[rid]['exact']['equal'], rid)
        self.assertIsNone(rungs['fp16']['exact']['against'])
        self.assertLess(abs(rungs['fp16']['psnr_db'] - rungs['overlap']['psnr_db']), 0.01)
        for rid, size in (('tiles512-1', 512), ('tiles512-4', 512), ('tiles256-4', 256)):
            self.assertEqual(len(rungs[rid]['tiles']), len(tile_grid(H, W, size)), rid)
        self.assertTrue(data['anatomy']['whole'])
        self.assertEqual(data['anatomy']['label'], 'instrumented pass, not the timed one')

    def test_rung_error_keeps_other_rungs(self):
        # Fault injected inside a real worker: one tile (the first of the tiles512-4 warm-up) of the 512 file raises an out-of-memory error, as a real
        # OOM would, so decode_tiled itself raises "Tile at ... failed to decode". Other rungs are real.
        real, hit, calls = scheduler.decode_batch, [], itertools.count(1)
        skip = prepared['files']['t512']['tiles']  # the untimed 1-worker t512 reference decodes first, unharmed

        def flaky(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread() and next(calls) == skip + 1:
                hit.append(1)
                raise torch.cuda.OutOfMemoryError('injected')
            return real(*args, **kwargs)

        emitted = []
        with mock.patch.object(scheduler, 'decode_batch', flaky):
            data, _ = ladder.race(session, decoders, prepared, ['overlap', 'tiles512-4', 'fp16'],
                                  {}, lambda *a: None, emitted.append)
        overlap, tiled, fp16 = data['rungs']
        self.assertTrue(hit)
        self.assertIn('failed to decode', tiled['error'])
        self.assertIs(overlap['exact']['equal'], True)  # real untimed stock reference
        self.assertGreater(overlap['ms'], 0)
        self.assertGreater(fp16['ms'], 0)  # the race continued after the failed rung
        self.assertEqual(len(emitted), 3)

    def test_prepare_reuses_saved_files(self):
        files_dir = Path(tmp.name) / 'files'
        before = {p: p.stat().st_mtime_ns for p in files_dir.rglob('*') if p.is_file()}
        steps = []
        again = ladder.prepare_photo(session, 'clic', prepared['item']['stem'], files_dir, lambda *a: steps.append(a))
        self.assertTrue(any('reused' in label for label, *_ in steps), steps)
        self.assertFalse(any(label.startswith('Encode') for label, *_ in steps), steps)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in files_dir.rglob('*') if p.is_file()})
        self.assertEqual(again['blobs'], prepared['blobs'])

    def test_kodak_workers_identical(self):
        runs = []
        ladder.prepare_kodak(session, Path(tmp.name) / 'files', lambda *a: None)
        data, files = ladder.kodak(session, decoders, Path(tmp.name) / 'files', [1, 4], {}, lambda *a: None, runs.append)
        self.assertEqual([r['workers'] for r in data['runs']], [1, 4])
        for run in data['runs']:
            self.assertEqual(run['identical'], 24)
            self.assertEqual(len(run['photos']), 24)
            self.assertGreater(run['wall_ms'], 0)
        self.assertTrue(all(files[p['thumb']] for p in data['runs'][0]['photos']))


if __name__ == '__main__':
    unittest.main()
