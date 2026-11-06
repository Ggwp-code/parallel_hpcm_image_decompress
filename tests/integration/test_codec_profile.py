"""Profile the public decoder on the eight fixed real development photographs."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from hpcm_bench.protocol import sha256_file
from scripts.profile_codec_blocks import profile_development

ROOT = Path(__file__).resolve().parents[2]
KODAK_RUN = ROOT / 'results/shared-codec-kodak-v1'
CLIC_RUN = ROOT / 'results/shared-codec-clic-v1'


class PublicCodecProfileTests(unittest.TestCase):
    def test_profiles_exact_public_decodes_of_all_manifest_development_files(self):
        kodak = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        clic = json.loads((ROOT / 'docs/clic2020-native-manifest.json').read_text())['images'][:8]
        expected = {item['path']: item for item in kodak + clic if item['split'] == 'development'}
        self.assertEqual(len(expected), 8)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'profile'
            report = profile_development(KODAK_RUN, CLIC_RUN, output)
            self.assertEqual(report, json.loads((output / 'report.json').read_text()))
            self.assertEqual(report['scope'], 'instrumented development diagnostic')
            self.assertEqual(len(report['images']), 8)
            self.assertEqual({row['image'] for row in report['images']}, set(expected))
            self.assertTrue(report['final_provenance_guard_executed'])
            for row in report['images']:
                with self.subTest(image=row['image']):
                    self.assertEqual(row['split'], 'development')
                    self.assertEqual(row['original_hw'], expected[row['image']]['hw'])
                    self.assertEqual(row['regions']['hpcm.g_s']['calls'], 1)
                    self.assertEqual(row['regions']['hpcm.y_spatial_prior_s3']['calls'], 6)
                    self.assertEqual(row['regions']['hpcm.complete_decode']['calls'], 1)
                    self.assertIs(row['exact_evidence'], True)
                    self.assertEqual(row['audit']['upstream_entropy_calls'], 12)
                    self.assertEqual(row['audit']['native_overlap_entropy_calls'], 12)
                    self.assertTrue(row['audit']['instrumented_reconstruction_exact'])
                    self.assertEqual(sha256_file(output / row['trace']), row['trace_sha256'])
                    events = json.loads((output / row['trace']).read_text())['traceEvents']
                    self.assertTrue(any(event.get('cat') == 'kernel' for event in events))
                    self.assertTrue(any(event.get('cat') == 'user_annotation' and
                                        event.get('name') == 'hpcm.complete_decode' for event in events))
            for name, digest in report['implementation_sha256'].items():
                self.assertEqual(sha256_file(output / 'source-snapshot' / name), digest)
            original = (output / 'report.json').read_bytes()
            with self.assertRaises(FileExistsError):
                profile_development(KODAK_RUN, CLIC_RUN, output)
            self.assertEqual((output / 'report.json').read_bytes(), original)

    def test_relabeled_reporting_record_is_rejected_before_profiling(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / 'copied-kodak'
            shutil.copytree(KODAK_RUN, copied)
            record = copied / 'photo-00.json'
            row = json.loads(record.read_text())
            self.assertEqual(row['split'], 'development')
            row['split'] = 'reporting'
            record.write_text(json.dumps(row))
            report_path = copied / 'report.json'
            report = json.loads(report_path.read_text())
            report['images'][0] = row
            report_path.write_text(json.dumps(report))
            output = Path(directory) / 'must-not-exist'
            # A constructor guard proves validation occurs before any model or
            # profiler operation; no decode results or events are fabricated.
            with patch('scripts.profile_codec_blocks.CodecSession',
                       side_effect=AssertionError('Model construction preceded validation')) as session:
                with self.assertRaisesRegex(ValueError, 'split'):
                    profile_development(copied, CLIC_RUN, output)
                session.assert_not_called()
            self.assertFalse(output.exists())
