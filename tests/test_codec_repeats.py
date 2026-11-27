"""Copies of saved real Kodak evidence are rejection fixtures, never sessions."""

import copy
import json
from pathlib import Path
import statistics
import tempfile
import unittest

from scripts.analyze_codec_repeats import (
    _ratio_summary,
    _session_ratios,
    _validate_integration_record,
    summarize_sessions,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/shared-codec-kodak-v1'


class CodecRepeatGuards(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def copy_run(self, name, distinguish=False):
        """Keep measured rows/bitstreams untouched; alter metadata only to reject."""
        target = self.directory / name
        target.mkdir()
        for source in RUN.iterdir():
            if source.name in {'run.json', 'report.json'}:
                target.joinpath(source.name).write_bytes(source.read_bytes())
            else:
                target.joinpath(source.name).symlink_to(source, target_is_directory=source.is_dir())
        if distinguish:
            report = json.loads((target / 'report.json').read_text())
            report['rejection_fixture'] = name
            (target / 'report.json').write_text(json.dumps(report))
        return target

    def test_reusing_same_run_is_duplicate_before_other_guards(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summarize_sessions([RUN, RUN, RUN], 'kodak')

    def test_symlink_alias_is_duplicate(self):
        alias = self.directory / 'alias'
        alias.symlink_to(RUN, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summarize_sessions([RUN, alias, RUN], 'kodak')

    def test_missing_final_report_is_incomplete_before_duplicate_digest(self):
        runs = [self.copy_run(str(index)) for index in range(3)]
        (runs[1] / 'report.json').unlink()
        with self.assertRaisesRegex(ValueError, 'complete'):
            summarize_sessions(runs, 'kodak')

    def test_copied_report_is_duplicate_even_in_different_directories(self):
        runs = [self.copy_run(str(index)) for index in range(3)]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summarize_sessions(runs, 'kodak')

    def test_changed_revision_must_also_agree_with_final_report(self):
        runs = [self.copy_run(str(index)) for index in range(3)]
        metadata = json.loads((runs[1] / 'run.json').read_text())
        metadata['source_revision'] = '0' * 40
        (runs[1] / 'run.json').write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'identity.*source_revision'):
            summarize_sessions(runs, 'kodak')

    def test_agreeing_report_and_metadata_still_cannot_mix_revisions(self):
        runs = [self.copy_run(str(index), distinguish=True) for index in range(3)]
        for filename in ['run.json', 'report.json']:
            value = json.loads((runs[1] / filename).read_text())
            value['source_revision'] = '0' * 40
            (runs[1] / filename).write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'identity.*source_revision'):
            summarize_sessions(runs, 'kodak')

    def test_one_actual_session_does_not_establish_repeat_evidence(self):
        with self.assertRaisesRegex(ValueError, 'at least three'):
            summarize_sessions([RUN], 'kodak')

    def test_historical_metadata_cannot_invent_hardware_identity(self):
        runs = [self.copy_run(str(index), distinguish=True) for index in range(3)]
        with self.assertRaisesRegex(ValueError, 'identity.*missing'):
            summarize_sessions(runs, 'kodak')

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'dataset'):
            summarize_sessions([RUN], 'unknown')

    def test_ratios_use_same_image_same_session_controls_and_split(self):
        rows = json.loads((RUN / 'report.json').read_text())['images']
        result = _session_ratios(rows)
        for split in ['development', 'reporting']:
            selected = [row for row in rows if row['split'] == split]
            self.assertEqual(result[split]['images'], len(selected))
            for candidate, control, key in [
                ('native-serial', 'upstream', 'native_serial_vs_upstream'),
                ('native-overlap', 'upstream', 'native_overlap_vs_upstream'),
                ('native-overlap', 'native-serial', 'native_overlap_vs_native_serial'),
            ]:
                expected = [row['variants'][control]['median_ms'] /
                            row['variants'][candidate]['median_ms'] for row in selected]
                self.assertEqual(result[split]['ratios'][key], statistics.geometric_mean(expected))
                self.assertEqual([row['ratios'][key] for row in result[split]['per_image']], expected)

    def test_ratio_summary_has_session_range_without_confidence_interval(self):
        # Arithmetic fixture from three actual photo ratios, not three sessions.
        rows = json.loads((RUN / 'report.json').read_text())['images'][:3]
        values = [row['variants']['upstream']['median_ms'] /
                  row['variants']['native-overlap']['median_ms'] for row in rows]
        self.assertEqual(_ratio_summary(values), {
            'median': statistics.median(values), 'min': min(values), 'max': max(values)})

    def test_candidate_free_actual_record_cannot_supply_ratios(self):
        rows = copy.deepcopy(json.loads((RUN / 'report.json').read_text())['images'])
        del rows[0]['variants']['native-overlap']
        with self.assertRaisesRegex(ValueError, 'candidate|backend'):
            _session_ratios(rows)


class CodecIntegrationRecordGuards(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((RUN / 'photo-00.json').read_text())
        self.checkpoint = json.loads((ROOT / 'results/baseline/report.json').read_text())['checkpoint_sha256']

    def test_actual_saved_integration_record_is_coherent(self):
        _validate_integration_record(self.row, RUN, self.checkpoint)

    def test_missing_encoded_audit_is_rejected(self):
        for value in (None, {}, False):
            with self.subTest(audit=value):
                row = copy.deepcopy(self.row)
                row['encoded_audit'] = value
                with self.assertRaisesRegex(ValueError, 'encoded audit'):
                    _validate_integration_record(row, RUN, self.checkpoint)

    def test_each_missing_or_nontrue_exact_audit_flag_is_rejected(self):
        for key in ('exact_residuals_and_indices', 'exact_latents', 'exact_reconstruction'):
            for value in (None, False, 1):
                with self.subTest(flag=key, value=value):
                    row = copy.deepcopy(self.row)
                    if value is None:
                        del row['encoded_audit'][key]
                    else:
                        row['encoded_audit'][key] = value
                    with self.assertRaisesRegex(ValueError, 'encoded audit'):
                        _validate_integration_record(row, RUN, self.checkpoint)

    def test_incomplete_entropy_audit_is_rejected(self):
        for value in (None, 11, 12.0):
            with self.subTest(entropy_calls=value):
                row = copy.deepcopy(self.row)
                row['encoded_audit']['entropy_calls'] = value
                with self.assertRaisesRegex(ValueError, 'encoded audit'):
                    _validate_integration_record(row, RUN, self.checkpoint)

    def test_missing_public_encode_metadata_is_rejected(self):
        row = copy.deepcopy(self.row)
        del row['public_encode_metadata']
        with self.assertRaisesRegex(ValueError, 'public encode'):
            _validate_integration_record(row, RUN, self.checkpoint)

    def test_incoherent_public_encode_fields_are_rejected(self):
        changes = {'operation': 'decode', 'original_hw': [1, 1], 'padded_hw': [256, 256],
                   'container_bytes': self.row['container_bytes'] + 1, 'payload_bytes': 1,
                   'checkpoint_sha256': '0' * 64}
        for key, value in changes.items():
            with self.subTest(field=key):
                row = copy.deepcopy(self.row)
                row['public_encode_metadata'][key] = value
                with self.assertRaisesRegex(ValueError, 'public encode'):
                    _validate_integration_record(row, RUN, self.checkpoint)

    def test_missing_public_encode_fields_are_rejected(self):
        for key in ('operation', 'original_hw', 'padded_hw', 'container_bytes',
                    'payload_bytes', 'checkpoint_sha256'):
            with self.subTest(field=key):
                row = copy.deepcopy(self.row)
                del row['public_encode_metadata'][key]
                with self.assertRaisesRegex(ValueError, 'public encode'):
                    _validate_integration_record(row, RUN, self.checkpoint)

    def test_agreeing_metadata_cannot_change_actual_file_geometry_or_size(self):
        for key, value in (('original_hw', [1, 1]), ('padded_hw', [256, 256]),
                           ('container_bytes', self.row['container_bytes'] + 1)):
            with self.subTest(field=key):
                row = copy.deepcopy(self.row)
                row[key] = value
                row['public_encode_metadata'][key] = value
                with self.assertRaisesRegex(ValueError, 'public encode'):
                    _validate_integration_record(row, RUN, self.checkpoint)


if __name__ == '__main__':
    unittest.main()
