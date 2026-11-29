import subprocess
import unittest
from unittest import mock

from hpcm_demo import ladder


class GpuPowerTests(unittest.TestCase):
    def test_missing_nvidia_smi_gives_none(self):
        with mock.patch.object(subprocess, 'run', side_effect=FileNotFoundError):
            self.assertEqual(ladder.gpu_power(), {'gpu_power_limit_w': None, 'gpu_power_default_w': None})

    def test_parses_both_values(self):
        done = subprocess.CompletedProcess([], 0, stdout='40.00, 115.00\n')
        with mock.patch.object(subprocess, 'run', return_value=done):
            self.assertEqual(ladder.gpu_power(), {'gpu_power_limit_w': 40.0, 'gpu_power_default_w': 115.0})


if __name__ == '__main__':
    unittest.main()
