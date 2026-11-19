"""Cross-device script round trip on real saved Kodak files (same device), plus fault injection.

Run with the research interpreter; a missing CUDA, checkpoint, CompressAI or native coder fails:
  .runtime/research-venv/bin/python -m unittest discover -s tests/integration_research -v
"""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from hpcm_bench.protocol import sha256_file
from hpcm_research.variants import CANDIDATES
from scripts.cross_device_exactness import decode, encode, kodak

CHECKPOINTS = ('hpcm-base-mse-0.0067', 'compressai-hyperprior-mse-1')


class CrossDeviceTests(unittest.TestCase):
    def test_same_device_round_trip_is_exact_and_corrupted_evidence_is_a_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            encoded = directory / 'encoded'
            encode(encoded, CHECKPOINTS, kodak()[:2])
            with self.assertRaises(FileExistsError):
                encode(encoded, CHECKPOINTS, kodak()[:2])
            report = decode(encoded, directory / 'decoded', 'cuda')
            self.assertEqual(list(report['results']), list(CHECKPOINTS))
            for checkpoint, results in report['results'].items():
                exact = [name for name in results if name.startswith('exact')]
                self.assertEqual(len(exact), 3 if checkpoint.startswith('hpcm') else 1)
                for name, result in results.items():
                    with self.subTest(checkpoint=checkpoint, decoder=name):
                        if name in exact or (name in CANDIDATES and CANDIDATES[name][1] != 'tensorrt'
                                             and CANDIDATES[name][2] == 'g_s'):
                            # Same device: exact decoders and terminal-only candidates keep every entropy decision.
                            self.assertEqual(result['counts'], {'pass': 2}, result)
                        if name in exact:
                            self.assertEqual(result['pixel_identical_images'], 2)
                            self.assertEqual(result['max_abs_pixel_delta_255'], 0)
                        if result['status'] == 'run':
                            self.assertEqual(sum(result['counts'].values()), 2)
                            for image in result['images']:
                                self.assertEqual(image['outcome'] == 'pass', image['valid'], image)

            # Fault injection on real data: one stored table index of image 0 changed.
            faulty = directory / 'faulty'
            shutil.copytree(encoded, faulty)
            manifest = json.loads((faulty / 'manifest.json').read_text())
            manifest['checkpoints'] = manifest['checkpoints'][:1]
            row = manifest['checkpoints'][0]['images'][0]
            path = faulty / CHECKPOINTS[0] / row['evidence']
            evidence = torch.load(path, weights_only=True)
            symbols, indexes = evidence['steps'][5]
            indexes = indexes.clone()
            indexes[0] += 1
            evidence['steps'][5] = (symbols, indexes)
            path.unlink()
            torch.save(evidence, path)
            (faulty / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, 'Hash verification failed'):  # fail closed before decoding
                decode(faulty, directory / 'refused', 'cuda')
            self.assertFalse((directory / 'refused').exists())
            row['evidence_sha256'] = sha256_file(path)
            (faulty / 'manifest.json').write_text(json.dumps(manifest))
            report = decode(faulty, directory / 'fault-decoded', 'cuda')
            for name in ('exact-upstream', 'exact-native-serial', 'exact-native-overlap', 'eager-g_s-fp16'):
                first, second = report['results'][CHECKPOINTS[0]][name]['images']
                self.assertEqual((first['outcome'], first['difference']), ('entropy mismatch', 'step 5 table indices'))
                self.assertEqual(second['outcome'], 'pass')


if __name__ == '__main__':
    unittest.main()
