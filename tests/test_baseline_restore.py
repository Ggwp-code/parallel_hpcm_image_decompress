"""Restore actual archived codec fixtures without replacing user files."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'artifacts/baselines/hpcm-foundation-2026-11-06'
SCRIPT = ROOT / 'scripts/restore_baseline.py'


class RealBaselineRestoreTests(unittest.TestCase):
    def invoke(self, destination, *extra):
        return subprocess.run([sys.executable, str(SCRIPT), '--bundle', str(BUNDLE), '--root', str(destination), *extra],
                              capture_output=True, text=True, timeout=90)

    def test_actual_archive_restores_fixtures_and_refuses_changed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            restored = self.invoke(root)
            self.assertEqual(restored.returncode, 0, restored.stderr)
            info = json.loads(restored.stdout)
            self.assertEqual(info['files'], 334)
            path = Path('results/overlap-kodak-v1/files/kodim01.hpcm')
            self.assertEqual((root / path).read_bytes(), (ROOT / path).read_bytes())
            verified = self.invoke(root, '--verify-only')
            self.assertEqual(verified.returncode, 0, verified.stderr)
            damaged = (root / path).read_bytes() + b'\0'
            (root / path).write_bytes(damaged)
            refused = self.invoke(root)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn('differs', refused.stderr)
            self.assertEqual((root / path).read_bytes(), damaged)

    def test_real_archive_cannot_follow_a_destination_symlink_outside_root(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            root, outside = work / 'restore', work / 'outside'
            root.mkdir()
            outside.mkdir()
            (root / '.runtime').symlink_to(outside, target_is_directory=True)
            refused = self.invoke(root)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn('outside', refused.stderr)
            self.assertEqual(list(outside.iterdir()), [])
