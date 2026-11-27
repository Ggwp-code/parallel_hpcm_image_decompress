import unittest
import numpy as np

from hpcm_bench.stage_study import measure, rotating_orders


class StudyEvidenceGuards(unittest.TestCase):
    def test_each_control_occupies_each_timing_position_equally(self):
        names = ['original', 'linear', 'binary', 'lut']
        orders = rotating_orders(names, 30)
        self.assertEqual(len(orders), 32)
        for position in range(4):
            self.assertEqual([sum(order[position] == name for order in orders) for name in names], [8, 8, 8, 8])

    def test_measured_reference_binary_identity_is_recorded(self):
        from pathlib import Path
        from hpcm_bench.stage_study import provenance
        from hpcm_bench.stage_corpus import load_native, reference_ans
        from hpcm_bench.protocol import sha256_file
        evidence = provenance(load_native())
        self.assertEqual(evidence['reference_native']['extensions']['unbounded_ans']['sha256'],
                         sha256_file(Path(reference_ans().__file__)))

    def test_missing_decoder_outputs_cannot_be_reported_as_fast(self):
        expected = [np.array([1, 2], dtype=np.int32)]
        with self.assertRaisesRegex(RuntimeError, 'output count'):
            measure(lambda: [], expected, warmup=0, repeats=1)


if __name__ == '__main__':
    unittest.main()
