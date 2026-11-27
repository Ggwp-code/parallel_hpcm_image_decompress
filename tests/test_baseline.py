import unittest

from hpcm_bench.baseline import assert_step, crop_image, pad_image


class BaselineTests(unittest.TestCase):
    def test_odd_dimensions_round_trip_through_padding(self):
        import torch
        original = torch.ones(1, 3, 5, 7)
        padded = pad_image(original)
        self.assertEqual(tuple(padded.shape), (1, 3, 256, 256))
        self.assertEqual(padded[0, 0, 124, 124].item(), 0)
        self.assertEqual(padded[0, 0, 125, 124].item(), 1)
        self.assertEqual(padded[0, 0, 129, 130].item(), 1)
        self.assertEqual(padded[0, 0, 130, 130].item(), 0)
        self.assertTrue(torch.equal(crop_image(padded, (5, 7)), original))

    def test_symbol_mismatch_aborts_correctness_audit(self):
        import torch
        with self.assertRaisesRegex(RuntimeError, 'symbols'):
            assert_step(torch.tensor([1, 2]), torch.tensor([1, 3]), torch.tensor([0, 1]), torch.tensor([0, 1]))

    def test_probability_index_mismatch_aborts_correctness_audit(self):
        import torch
        with self.assertRaisesRegex(RuntimeError, 'indices'):
            assert_step(torch.tensor([1, 2]), torch.tensor([1, 2]), torch.tensor([0, 1]), torch.tensor([0, 2]))

if __name__ == '__main__':
    unittest.main()
