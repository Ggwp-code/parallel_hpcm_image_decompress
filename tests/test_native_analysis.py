"""Reject incomplete or inconsistent measurements from actual saved photo runs."""

import copy
import json
from pathlib import Path
import unittest
import tempfile
import shutil

from hpcm_bench.native_analysis import validate_record, verify_run_metadata

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/native-full-v1'


class NativeMeasurementGuards(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((RUN / 'photo-00.json').read_text())

    def test_foreign_report_cannot_upgrade_real_partial_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'metadata'):
                verify_run_metadata(run)

    def test_changed_real_snapshot_identity_is_rejected(self):
        source = ROOT / 'results/native-clic-v1'
        metadata = json.loads((source / 'run.json').read_text())
        name = next(iter(metadata['implementation_sha256']))
        metadata['implementation_sha256'][name] = '0' * 64
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'run.json').write_text(json.dumps(metadata))
            (run / 'source-snapshot').symlink_to(source / 'source-snapshot', target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'snapshot'):
                verify_run_metadata(run)

    def test_actual_sources_can_be_verified_in_namespaced_snapshot_layout(self):
        source = ROOT / 'results/native-clic-v1'
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            metadata = json.loads((source / 'run.json').read_text())
            (run / 'run.json').write_text(json.dumps(metadata))
            for name in metadata['implementation_sha256']:
                target = run / 'source-snapshot' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / 'source-snapshot' / Path(name).name, target)
            actual = verify_run_metadata(run)
            self.assertTrue(actual['metadata_verified'])
            self.assertFalse(actual['verified_final_report'])

    def test_partial_run_has_no_verified_final_provenance(self):
        self.assertFalse(verify_run_metadata(RUN)['verified_final_report'])

    def test_real_completed_measurement_survives_validation(self):
        validate_record(self.row, RUN)

    def test_truncated_real_round_cannot_support_a_claim(self):
        row = copy.deepcopy(self.row)
        row['rounds'][0]['samples_ms']['upstream'].pop()
        with self.assertRaisesRegex(ValueError, 'five samples'):
            validate_record(row, RUN)

    def test_changed_real_file_identity_cannot_support_a_claim(self):
        row = copy.deepcopy(self.row)
        row['file_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'file identity'):
            validate_record(row, RUN)

    def test_reported_speed_cannot_disagree_with_real_samples(self):
        row = copy.deepcopy(self.row)
        row['variants']['native-serial']['median_ms'] /= 2
        with self.assertRaisesRegex(ValueError, 'summary'):
            validate_record(row, RUN)


if __name__ == '__main__':
    unittest.main()
