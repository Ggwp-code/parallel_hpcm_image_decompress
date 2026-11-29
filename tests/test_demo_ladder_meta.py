import subprocess
import unittest
from unittest import mock

from hpcm_demo import ladder


class GpuPowerTests(unittest.TestCase):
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
