import unittest

from hpcm_bench.evaluate import relative_speedups, summarize_experiment


class EvaluationMathTests(unittest.TestCase):
    def test_dataset_speedup_is_geometric_not_arithmetic(self):
        # Two measured-image ratios of 2 and 1/2 cancel multiplicatively.
        records = [
            {'split': 'reporting', 'variants': {'upstream': {'median_ms': 20}, 'deferred-serial': {'median_ms': 40}, 'fusion-overlap': {'median_ms': 10}}},
            {'split': 'reporting', 'variants': {'upstream': {'median_ms': 10}, 'deferred-serial': {'median_ms': 20}, 'fusion-overlap': {'median_ms': 20}}},
        ]
        summary = summarize_experiment(records)['reporting']
        self.assertEqual(summary['images'], 2)
        self.assertEqual(summary['geomean_speedup_vs_upstream']['fusion-overlap'], 1)
        self.assertEqual(summary['geomean_speedup_vs_serial_control']['fusion-overlap'], 2)
        self.assertIsNone(summarize_experiment(records)['development'])

    def test_paired_round_ratios_include_both_controls(self):
        ratios = relative_speedups({'upstream': 20, 'deferred-serial': 25, 'fusion-overlap': 10})
        self.assertEqual(ratios['vs_upstream']['fusion-overlap'], 2)
        self.assertEqual(ratios['vs_serial_control']['fusion-overlap'], 2.5)

    def test_zero_latency_cannot_create_a_speedup_claim(self):
        records = [{'split': 'development', 'variants': {'upstream': {'median_ms': 10}, 'fusion-overlap': {'median_ms': 0}}}]
        with self.assertRaises(ValueError):
            summarize_experiment(records)
