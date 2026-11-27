import json
import statistics
import tempfile
import unittest
from pathlib import Path

from scripts import aggregate_parallel_results as agg

NAMES = ['serial-session', 'engine-1', 'lockstep-2']


def kodak_report(engine_samples, failures=(), engine_exact=True, revision='r1'):
    def entry(samples):
        return {'throughput_img_s': statistics.median(samples), 'samples': samples,
                'latency_p50_ms': 100.0, 'latency_p90_ms': 120.0}
    variants = {'serial-session': {'exact': True, 'development': entry([1.0] * 3), 'reporting': entry([1.0] * 3)},
                'engine-1': {'exact': engine_exact, 'development': entry(engine_samples), 'reporting': entry(engine_samples)},
                'lockstep-2': {'exact': True, 'development': entry([2.0] * 3), 'reporting': entry([2.0] * 3)}}
    return {'checkpoint_sha256': 'c', 'splits': {'development': [1, 2], 'reporting': [3]}, 'source_revision': revision,
            'complete': not failures, 'failures': list(failures), 'variants': variants,
            'lockstep_audit': {'2': {'exact': True, 'first_difference': None}},
            'phase_breakdown_ms': {n: {'decode': 5.0} for n in NAMES}}


def tiled_report(digest='a' * 64):
    ms = {'whole': 100.0, 'tiled-1-t512': 110.0, 'tiled-2-t512': 90.0, 'tiled-4-t512': 80.0, 'lockstep-4-t512': 95.0}
    photo = {'image': 'p1.png', 'split': None, 'failures': [], 'rd': {'whole': {'file_sha256': digest}, 'tiled-512': {'file_sha256': 'b'}},
             'timing': {'median_ms': ms, 'peak_gpu_bytes': {n: 1 << 30 for n in ms}}}
    return {'checkpoint_sha256': {'0.0067': 'c'}, 'tile_sizes': [512], 'source_revision': 'r1', 'complete': True, 'failures': [],
            'rates_run': ['0.0067'], 'photos': {'0.0067': [photo]},
            'rd': {'tiled-512': {'table': [], 'bd_rate': {'undefined': 'timing-only run'}}}}


def write(root, name, report=None, aborted=None):
    d = Path(root) / name
    d.mkdir()
    if report is not None:
        (d / 'report.json').write_text(json.dumps(report))
    if aborted is not None:
        (d / 'aborted.json').write_text(json.dumps(aborted))
    return str(d)


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_median_of_process_medians_not_pooled(self):
        sets = [[1.0] * 7, [10.0] * 3, [20.0] * 3]
        dirs = [write(self.tmp.name, f's{i}', kodak_report(s)) for i, s in enumerate(sets)]
        out = agg.aggregate_kodak(dirs)
        pooled = statistics.median([x for s in sets for x in s])
        self.assertEqual(pooled, 1.0)
        v = out['splits']['reporting']['variants']['engine-1']
        self.assertEqual(v['throughput_img_s'], {'median': 10.0, 'min': 1.0, 'max': 20.0})
        self.assertEqual(v['speedup_vs_serial']['median'], 10.0)
        self.assertEqual(out['processes'], 3)

    def test_failure_removes_speedup_and_is_listed(self):
        fail = {'variant': 'engine-1', 'phase': 'timing', 'round': 0, 'error_type': 'OutOfMemoryError'}
        dirs = [write(self.tmp.name, 's1', kodak_report([5.0] * 3)),
                write(self.tmp.name, 's2', kodak_report([5.0] * 3, failures=[fail], engine_exact=False))]
        out = agg.aggregate_kodak(dirs)
        v = out['splits']['reporting']['variants']['engine-1']
        self.assertNotIn('speedup_vs_serial', v)
        self.assertNotIn('throughput_img_s', v)
        self.assertEqual(v['failures'][0]['source'], dirs[1])
        self.assertEqual(out['failures'][0]['variant'], 'engine-1')
        self.assertTrue(out['incomplete'])
        self.assertIn('speedup_vs_serial', out['splits']['reporting']['variants']['lockstep-2'])

    def test_aborted_directory_listed_not_counted(self):
        dirs = [write(self.tmp.name, 's1', kodak_report([5.0] * 3)), write(self.tmp.name, 's2', aborted={'why': 'oom'})]
        out = agg.aggregate_kodak(dirs)
        self.assertEqual(out['processes'], 1)
        self.assertTrue(out['incomplete'])
        self.assertEqual([f['kind'] for f in out['failures']], ['aborted'])
        self.assertEqual(out['failures'][0]['source'], dirs[1])

    def test_differing_file_digest_fails_loudly(self):
        dirs = [write(self.tmp.name, 's1', tiled_report('a' * 64)), write(self.tmp.name, 's2', tiled_report('d' * 64))]
        with self.assertRaises(agg.Inconsistent):
            agg.aggregate_tiled(dirs, 'tecnick')
        with self.assertRaises(SystemExit) as cm:
            agg.main(['--tecnick', *dirs, '--label', 'x', '--output-dir', self.tmp.name])
        self.assertNotEqual(cm.exception.code, 0)

    def test_tiled_speedup_and_refuse_overwrite(self):
        dirs = [write(self.tmp.name, 's1', tiled_report()), write(self.tmp.name, 's2', tiled_report())]
        out, _ = agg.aggregate_tiled(dirs, 'tecnick')
        v = out['tile_sizes']['512']['variants']
        self.assertAlmostEqual(v['tiled-4']['speedup_vs_whole']['median'], 100 / 80)
        self.assertEqual(out['tile_sizes']['512']['bd_rate_undefined'], 'no full (all-rate) run among the sources')
        self.assertTrue(out['encode_identical_across_processes'])
        args = ['--tecnick', *dirs, '--label', 'x', '--output-dir', self.tmp.name]
        agg.main(args)
        with self.assertRaises(SystemExit):
            agg.main(args)


if __name__ == '__main__':
    unittest.main()
