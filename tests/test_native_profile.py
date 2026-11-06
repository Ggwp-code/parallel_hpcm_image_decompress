"""Real CLIC traces include auxiliary cuDNN streams inside one synthesis call."""

import json
from pathlib import Path
import unittest

from scripts.profile_native_blocks import summarize_regions

ROOT = Path(__file__).resolve().parents[1]


class NativeProfileGuards(unittest.TestCase):
    def test_auxiliary_cuda_streams_do_not_inflate_synthesis_calls_or_time(self):
        events = json.loads((ROOT / 'results/native-blocks-v1/clic-trace.json').read_text())['traceEvents']
        actual = summarize_regions(events)['hpcm.g_s']
        cpu_calls = [e for e in events if e.get('name') == 'hpcm.g_s' and e.get('cat') == 'user_annotation' and e.get('ph') == 'X']
        gpu_spans = [e for e in events if e.get('name') == 'hpcm.g_s' and e.get('cat') == 'gpu_user_annotation' and e.get('ph') == 'X']
        self.assertEqual(len(cpu_calls), 1)
        self.assertGreater(len(gpu_spans), 1)
        self.assertEqual(actual['calls'], len(cpu_calls))
        self.assertLess(actual['gpu_annotation_union_ms'], sum(e['dur'] for e in gpu_spans) / 1000)
        self.assertAlmostEqual(actual['gpu_annotation_union_ms'], max(e['dur'] for e in gpu_spans) / 1000, places=5)
