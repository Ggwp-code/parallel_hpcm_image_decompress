"""Native coder integration on actual saved HPCM photograph workloads."""

import json
from pathlib import Path
import unittest

import numpy as np

from hpcm_bench.bitstream import unpack_bitstream
from hpcm_bench.stage_corpus import ROOT, load_corpus, load_native, reference_ans


class RealStageCoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = load_native()
        cls.corpus = load_corpus()
        with np.load(ROOT / cls.corpus['tables']['path'], allow_pickle=False) as data:
            cls.tables = {key: data[key].copy() for key in data.files}
        cls.ans = reference_ans()

    def encode(self, symbols, indexes, table):
        encoder = self.ans.ubransEncoder()
        encoder.encode_with_indexes(np.ascontiguousarray(symbols), np.ascontiguousarray(indexes),
                                    self.tables[f'{table}_cdf'], self.tables[f'{table}_lengths'], self.tables[f'{table}_offsets'])
        return encoder.flush()

    def test_original_real_streams_decode_with_all_lookup_controls(self):
        for lookup in ['linear', 'binary', 'lut']:
            tables = {kind: self.backend.CdfTable(self.tables[f'{kind}_cdf'], self.tables[f'{kind}_lengths'], self.tables[f'{kind}_offsets'], lookup)
                      for kind in ['y', 'z']}
            for item in self.corpus['images']:
                with self.subTest(lookup=lookup, photo=item['id']), np.load(ROOT / item['path'], allow_pickle=False) as data:
                    encoded = unpack_bitstream((ROOT / item['source_file']).read_bytes(), self.corpus['checkpoint_sha256'])
                    main = self.backend.Decoder(encoded['strings'][0])
                    hyper = self.backend.Decoder(encoded['strings'][1])
                    for stage in range(12):
                        decoder, kind = (hyper, 'z') if stage == 0 else (main, 'y')
                        result = decoder.decode(data[f'indexes_{stage:02d}'], tables[kind])
                        np.testing.assert_array_equal(result, data[f'symbols_{stage:02d}'])
                    self.assertTrue(main.finished())
                    self.assertTrue(hyper.finished())

    def test_real_stages_parallel_workers_preserve_all_symbols(self):
        table = self.backend.CdfTable(self.tables['y_cdf'], self.tables['y_lengths'], self.tables['y_offsets'], 'lut')
        for item in self.corpus['images']:
            with np.load(ROOT / item['path'], allow_pickle=False) as data:
                for stage in range(1, 12):
                    symbols, indexes = data[f'symbols_{stage:02d}'], data[f'indexes_{stage:02d}']
                    boundaries = np.linspace(0, len(symbols), 5, dtype=int)
                    counts = np.diff(boundaries).astype(np.int32)
                    streams = [self.encode(symbols[a:b], indexes[a:b], 'y') for a, b in zip(boundaries[:-1], boundaries[1:])]
                    for workers in [1, 2, 4]:
                        with self.subTest(photo=item['id'], stage=stage, workers=workers):
                            result = self.backend.decode_many(streams, indexes, counts, table, workers)
                            np.testing.assert_array_equal(result, symbols)

    def test_real_corpus_exercises_bypass_symbols(self):
        self.assertGreater(sum(sum(item['bypass_symbols']) for item in self.corpus['images']), 0)

    def test_truncated_real_stream_and_invalid_indices_fail_cleanly(self):
        item = self.corpus['images'][0]
        with np.load(ROOT / item['path'], allow_pickle=False) as data:
            indexes, symbols = data['indexes_01'], data['symbols_01']
            stream = self.encode(symbols, indexes, 'y')
            table = self.backend.CdfTable(self.tables['y_cdf'], self.tables['y_lengths'], self.tables['y_offsets'], 'binary')
            with self.assertRaises((ValueError, RuntimeError)):
                self.backend.Decoder(stream[:4])
            with self.assertRaises((ValueError, RuntimeError)):
                self.backend.Decoder(stream[:-4]).decode(indexes, table)
            bad = indexes.copy()
            bad[0] = len(self.tables['y_lengths'])
            with self.assertRaises((ValueError, RuntimeError)):
                self.backend.Decoder(stream).decode(bad, table)
            with self.assertRaises((ValueError, RuntimeError)):
                self.backend.decode_many([stream], indexes, np.array([len(indexes) - 1], dtype=np.int32), table, 2)


if __name__ == '__main__':
    unittest.main()
