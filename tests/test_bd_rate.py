import unittest

import numpy as np

from hpcm_parallel.analysis import bd_rate

PSNR = [28.0, 30.0, 32.0, 34.0, 36.0, 38.0]


def curve(psnrs, scale=1.0):
    # Exact cubic log10(rate) = f(psnr), strictly increasing on 28..38 dB.
    x = np.asarray(psnrs) - 33.0
    return [(float(scale * 10 ** (-0.5 + 0.08 * v + 0.002 * v**2 + 0.0001 * v**3)), p)
            for v, p in zip(x, psnrs)]


class BdRateTest(unittest.TestCase):
    def test_identical_curves_zero(self):
        r = bd_rate(curve(PSNR), curve(PSNR))
        self.assertAlmostEqual(r["bd_rate_percent"], 0.0, delta=1e-9)

    def test_ninety_percent_rate(self):
        r = bd_rate(curve(PSNR), curve(PSNR, 0.9))
        self.assertAlmostEqual(r["bd_rate_percent"], -10.0, delta=1e-6)

    def test_partial_overlap(self):
        r = bd_rate(curve(PSNR), curve(PSNR[2:], 0.9))
        self.assertAlmostEqual(r["bd_rate_percent"], -10.0, delta=1e-6)

    def test_disjoint_undefined(self):
        r = bd_rate(curve([28, 29, 30, 31]), curve([34, 35, 36, 37]))
        self.assertIn("undefined", r)
        self.assertNotIn("bd_rate_percent", r)

    def test_non_monotone_undefined(self):
        bad = curve(PSNR)
        bad[3] = (bad[3][0], 29.0)  # PSNR drops while rate rises
        self.assertIn("undefined", bd_rate(curve(PSNR), bad))

    def test_non_positive_rate_undefined(self):
        bad = curve(PSNR)
        bad[0] = (0.0, bad[0][1])
        self.assertIn("non-positive rate", bd_rate(curve(PSNR), bad)["undefined"])

    def test_three_points_undefined(self):
        self.assertIn("undefined", bd_rate(curve(PSNR[:3]), curve(PSNR[:3])))


if __name__ == "__main__":
    unittest.main()
