"""CUDA/NVML UUID representations must identify the same physical device."""

import unittest

from hpcm_bench.measurement import _gpu_uuid


class MeasurementIdentityTests(unittest.TestCase):
    def test_observed_cuda_uuid_gets_nvml_prefix(self):
        # Actual _CUuuid string observed on the project's RTX 3070 Laptop GPU.
        self.assertEqual(_gpu_uuid('f360f11c-2c83-0b00-0cd5-ebf5771ca6b0'),
                         'GPU-f360f11c-2c83-0b00-0cd5-ebf5771ca6b0')

    def test_nvml_form_does_not_get_a_second_prefix(self):
        value = 'GPU-f360f11c-2c83-0b00-0cd5-ebf5771ca6b0'
        self.assertEqual(_gpu_uuid(value), value)

    def test_partial_or_malformed_uuid_is_not_an_identity(self):
        for value in ['f360f11c', '', 'GPU-unknown']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                _gpu_uuid(value)
