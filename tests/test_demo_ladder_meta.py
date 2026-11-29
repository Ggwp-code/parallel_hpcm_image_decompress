import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock

from hpcm_demo import ladder


class GpuPowerTests(unittest.TestCase):
    def test_metadata_keeps_lower_available_power_limit(self):
        session = SimpleNamespace(checkpoint_sha256='test-checkpoint')
        for before, after, limit in ((40, 115, 40), (115, 40, 40), (None, 40, 40),
                                     (40, None, 40), (None, None, None)):
            with self.subTest(before=before, after=after):
                before_power = {'gpu_power_limit_w': before, 'gpu_power_default_w': 115.0}
                after_power = {'gpu_power_limit_w': after, 'gpu_power_default_w': None}
                with mock.patch.object(ladder, 'gpu_power', return_value=after_power), \
                     mock.patch.object(ladder.torch.cuda, 'get_device_name', return_value='test GPU'):
                    meta = ladder.meta(session, before_power)
                self.assertEqual((meta['gpu_power_limit_w'], meta['gpu_power_default_w']), (limit, 115.0))

    def test_missing_nvidia_smi_gives_none(self):
        with mock.patch.object(subprocess, 'run', side_effect=FileNotFoundError):
            self.assertEqual(ladder.gpu_power(), {'gpu_power_limit_w': None, 'gpu_power_default_w': None})

    def _out(self, text):
        done = subprocess.CompletedProcess([], 0, stdout=text + '\n')
        with mock.patch.object(subprocess, 'run', return_value=done):
            return ladder.gpu_power()

    def test_fields_parse_independently(self):
        for text, want in (('40.00, 115.00', (40.0, 115.0)), ('[N/A], 115.00', (None, 115.0)),
                           ('nan, 115.00', (None, 115.0)), ('40.00, inf', (40.0, None))):
            self.assertEqual(self._out(text), {'gpu_power_limit_w': want[0], 'gpu_power_default_w': want[1]}, text)

    def test_timeout_gives_none(self):
        with mock.patch.object(subprocess, 'run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 10)):
            self.assertEqual(ladder.gpu_power(), {'gpu_power_limit_w': None, 'gpu_power_default_w': None})


if __name__ == '__main__':
    unittest.main()
