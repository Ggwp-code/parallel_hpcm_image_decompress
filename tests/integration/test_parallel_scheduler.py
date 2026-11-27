"""The multi-stream scheduler and lock-step batching on real saved Kodak files."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import torch

from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream
from hpcm_bench.validation import assert_evidence
from hpcm_parallel.decoder import decode_batch
from hpcm_parallel.scheduler import ParallelDecoder, decode_lockstep
from hpcm_research.session import ResearchHpcmSession

ROOT = Path(__file__).resolve().parents[2]


class ParallelSchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        assert [item['id'] for item in cls.items] == list(range(1, 25))
        assert {tuple(item['hw']) for item in cls.items} == {(512, 768), (768, 512)}
        cls.session = ResearchHpcmSession('hpcm-base-mse-0.0067')
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.blobs = []
        for item in cls.items:
            saved = Path(directory.name) / f"kodak-{item['id']}.hpcm"
            cls.session.encode_file(ROOT / item['path'], saved)
            cls.blobs.append(saved.read_bytes())
        # Single-session native-overlap references, decoded before any worker runs.
        cls.references = [cls.session.decode(blob, audit=True) for blob in cls.blobs]
        torch.cuda.synchronize()

    def assert_exact(self, index, result):
        self.assertIsNone(result['error'])
        assert_evidence(self.references[index].evidence, result['evidence'])
        self.assertTrue(torch.equal(self.references[index].image, result['image']))
        self.assertEqual(tuple(result['image'].shape[-2:]), tuple(self.items[index]['hw']))

    def test_four_workers_exact_on_full_kodak(self):
        model = self.session.model
        for cache in (model.mask_for_two_part, model.mask_for_four_part, model.mask_for_eight_part, model.mask_for_rec_s2):
            cache.clear()  # cold: upstream rebuilds its per-shape masks inside the concurrent decodes
        timeline = []
        with ParallelDecoder(self.session, 4) as decoder:
            self.assertIs(decoder.session, self.session)
            results = decoder.decode_all(self.blobs, audit=True, timeline=timeline)
        self.assertEqual(len(results), 24)
        for index, result in enumerate(results):
            with self.subTest(image=self.items[index]['path']):
                self.assert_exact(index, result)
                self.assertIn(result['worker'], range(4))
                self.assertLessEqual(result['start_ns'], result['end_ns'])
        # A landscape and a portrait job overlapped on different workers, and the timeline names jobs by input index.
        landscape = [r for r, item in zip(results, self.items) if item['hw'] == [512, 768]]
        portrait = [r for r, item in zip(results, self.items) if item['hw'] == [768, 512]]
        self.assertTrue(any(a['worker'] != b['worker'] and a['start_ns'] < b['end_ns'] and b['start_ns'] < a['end_ns']
                            for a in landscape for b in portrait))
        self.assertEqual(Counter(index for phase, index, *_ in timeline if phase == 'rans'), {i: 12 for i in range(24)})

    def test_failed_job_does_not_stop_others(self):
        sha = self.session.checkpoint_sha256
        blobs = list(self.blobs)
        encoded = unpack_bitstream(blobs[5], sha)
        main, hyper = encoded['strings']
        blobs[5] = pack_bitstream({'strings': [main[:-64], hyper], 'shape': encoded['shape']},
                                  encoded['original_hw'], encoded['padded_hw'], sha)
        unpack_bitstream(blobs[5], sha)  # the container is valid; only the native coder can fail

        g_s = self.session.model.g_s
        job9_latents = self.references[9].evidence['latents']

        def out_of_memory(y_hat):
            # Fault injection inside job 9's real decode only, recognized by its exactly decoded latents.
            if y_hat.shape == job9_latents.shape and torch.equal(y_hat, job9_latents):
                raise torch.cuda.OutOfMemoryError('injected CUDA out of memory in g_s')
            return type(g_s).forward(g_s, y_hat)

        outcome = []

        def run():
            with ParallelDecoder(self.session, 4) as decoder:
                outcome.append(decoder.decode_all(blobs, audit=True))

        g_s.forward = out_of_memory
        try:
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(120)
        finally:
            del g_s.forward
        self.assertFalse(thread.is_alive(), 'decode_all did not finish within 120 s')
        results = outcome[0]
        self.assertEqual(len(results), 24)
        self.assertIn('rANS', results[5]['error'])
        self.assertIn('OutOfMemoryError', results[9]['error'])
        for index, result in enumerate(results):
            with self.subTest(image=self.items[index]['path']):
                if index in (5, 9):
                    self.assertIsNone(result['image'])
                else:
                    self.assert_exact(index, result)

    def test_lockstep_groups_by_shape(self):
        calls = []

        def recording(session, blobs, **kwargs):
            calls.append(blobs)
            return decode_batch(session, blobs, **kwargs)

        timeline = []
        with mock.patch('hpcm_parallel.scheduler.decode_batch', recording):
            results = decode_lockstep(self.session, self.blobs, 4, audit=True, timeline=timeline)
        # Consecutive runs of one orientation, cut greedily into chunks of at most 4.
        expected, chunk = [], []
        for index, item in enumerate(self.items):
            if chunk and (len(chunk) == 4 or self.items[chunk[0]]['hw'] != item['hw']):
                expected.append(chunk)
                chunk = []
            chunk.append(index)
        expected.append(chunk)
        self.assertEqual(calls, [[self.blobs[i] for i in chunk] for chunk in expected])
        # Every item carries its chunk's synchronized service span, shared by the whole chunk.
        for chunk in expected:
            stamps = {(results[i]['start_ns'], results[i]['end_ns']) for i in chunk}
            self.assertEqual(len(stamps), 1, f'chunk {chunk} items do not share one span')
            start, end = stamps.pop()
            self.assertLessEqual(start, end)
        # No blanket exactness (batching exactness is Task 3's audited experiment): each item is exact against
        # its own reference, which also proves input order, or carries its chunk's error.
        self.assertEqual(len(results), 24)
        rans = Counter(index for phase, index, *_ in timeline if phase == 'rans')
        for index, result in enumerate(results):
            with self.subTest(image=self.items[index]['path']):
                if result['error'] is None:
                    self.assert_exact(index, result)
                    self.assertEqual(rans[index], 12)
                else:
                    self.assertTrue(result['error'])
                    self.assertIsNone(result['image'])


if __name__ == '__main__':
    unittest.main()
