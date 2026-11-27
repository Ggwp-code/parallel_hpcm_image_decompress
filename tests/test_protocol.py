import math
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from hpcm_bench.protocol import native_provenance, sha256_file, summarize_ms, verify_upstream


class ProtocolTests(unittest.TestCase):
    def test_native_build_identity_cannot_follow_a_replaced_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / 'coder.so'
            binary.write_bytes(b'abc')
            digest = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
            build = Path(temp) / 'build.json'
            build.write_text(json.dumps({'extension_sha256': {'coder': digest}, 'compiler': 'fixture-c++', 'extra_compile_args': ['-O3']}))
            provenance = native_provenance({'coder': binary}, build)
            self.assertEqual(provenance['extensions']['coder']['sha256'], digest)
            self.assertEqual(provenance['build']['compiler'], 'fixture-c++')
            binary.write_bytes(b'replaced')
            with self.assertRaisesRegex(RuntimeError, 'build metadata'):
                native_provenance({'coder': binary}, build)

    def test_latency_summary_uses_interpolated_p95(self):
        result = summarize_ms([100, 1, 4, 2, 3])
        self.assertEqual(result['median_ms'], 3)
        self.assertAlmostEqual(result['p95_ms'], 80.8)
        self.assertEqual(result['repeats'], 5)

    def test_invalid_samples_cannot_be_reported(self):
        for samples in [[], [-1], [math.nan], [math.inf]]:
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                summarize_ms(samples)

    def test_single_sample_is_descriptive_not_a_confidence_estimate(self):
        result = summarize_ms([2.5])
        self.assertEqual(result['median_ms'], 2.5)
        self.assertEqual(result['p95_ms'], 2.5)
        self.assertEqual(result['repeats'], 1)

    def test_checkpoint_hash_covers_real_file_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint'
            path.write_bytes(b'abc')
            self.assertEqual(sha256_file(path), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')

    def test_wrong_revision_and_changed_sources_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def git(*args):
                return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, text=True).strip()
            git('init')
            source = root / 'codec.py'
            source.write_text('reference = True\n')
            git('add', 'codec.py')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fixture')
            commit = git('rev-parse', 'HEAD')
            self.assertEqual(verify_upstream(root, commit), commit)
            with self.assertRaisesRegex(RuntimeError, 'revision'):
                verify_upstream(root, '0' * 40)
            source.write_text('reference = False\n')
            with self.assertRaisesRegex(RuntimeError, 'modified'):
                verify_upstream(root, commit)
            source.write_text('reference = True\n')
            (root / 'unexpected.py').write_text('extra = True\n')
            with self.assertRaisesRegex(RuntimeError, 'modified'):
                verify_upstream(root, commit)


if __name__ == '__main__':
    unittest.main()
