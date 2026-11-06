"""Dataset boundaries must stay explicit in real-photo experiments."""

import json
from pathlib import Path
import unittest

from hpcm_bench.native_evaluate import select_items

ROOT = Path(__file__).resolve().parents[1]


class DatasetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.manifests = {name: json.loads((ROOT / path).read_text()) for name, path in [
            ('kodak', 'docs/kodak-manifest.json'), ('clic', 'docs/clic2020-native-manifest.json')]}

    def test_separate_clic_run_keeps_the_full_preselected_native_set(self):
        items = select_items(self.manifests, 'clic')
        self.assertEqual([item['path'] for _, item in items],
                         [item['path'] for item in self.manifests['clic']['images'][:8]])
        self.assertEqual(sum(item['split'] == 'reporting' for _, item in items), 6)
        self.assertEqual(sum(item['split'] == 'development' for _, item in items), 2)

    def test_kodak_selection_keeps_every_fixed_id(self):
        items = select_items(self.manifests, 'kodak')
        self.assertEqual([item['id'] for _, item in items], list(range(1, 25)))
        self.assertEqual(len(select_items(self.manifests, 'all')), 32)


if __name__ == '__main__':
    unittest.main()
