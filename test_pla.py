import unittest

import numpy as np

import pla
import sim


class MeasurementTests(unittest.TestCase):
    def test_area_and_units(self):
        a = np.zeros((40, 50), np.uint16)
        a[2:13, 7:28] = 55000
        stages, _ = pla.segment(a)
        rows, s = pla.measure(stages["mask"], .1)
        self.assertEqual(s["foreground_px"], 231)
        self.assertEqual(rows[0]["area_px2"], 200)
        self.assertAlmostEqual(s["mean"], 2.)
        self.assertIsNone(s["sd"])
        self.assertEqual(pla.measure(stages["mask"], min_px2=201)[1]["n"], 0)

    def test_hole_and_island(self):
        a = np.ones((21, 21), np.uint8)
        a[5:16, 5:16] = 0
        a[9:12, 9:12] = 1
        rows, s = pla.measure(a)
        # Hole outline wraps 11x11 empty pixels with four beveled corners.
        self.assertEqual(sorted(r["area_px2"] for r in rows), [4, 400-(12*12-2)])
        self.assertEqual(s["unit"], "px2")

    def test_parallel_fibers_do_not_merge(self):
        a = np.zeros((30, 30))
        a[8:12, 3:25] = a[13:17, 3:25] = 1
        stages, _ = pla.segment(a)
        self.assertEqual(pla.measure(stages["mask"])[1]["n"], 2)
        self.assertFalse(stages["mask"][12].any())
        self.assertTrue(stages["closed"].any())
        empty, _ = pla.segment(a, canny=(2000, 3000))
        self.assertFalse(empty["mask"].any())

    def test_roi_and_empty(self):
        a = np.zeros((30, 30))
        a[:, 15:] = 1
        roi = a == 0
        stages, _ = pla.segment(a, roi=roi)
        _, s = pla.measure(stages["mask"], roi=roi)
        self.assertEqual(s["valid_px"], 450)
        self.assertEqual(s["fraction"], 0.)
        self.assertIsNone(s["mean"])
        self.assertRaises(ValueError, pla.measure, a, pixel_um=0)
        self.assertRaises(ValueError, pla.segment, a, roi=~np.ones_like(roi))

    def test_statistics(self):
        s = pla.describe([1, 2, 3])
        self.assertAlmostEqual(s["sd"], 1)
        self.assertAlmostEqual(s["sem"], 1/np.sqrt(3))
        self.assertAlmostEqual(pla.compare([1, 2, 3], [2, 3, 4])["p"], .2878641347266908)
        self.assertRaises(ValueError, pla.compare, [1], [2, 3])


class ReconstructionTests(unittest.TestCase):
    def test_reconstruction(self):
        truth, raw, p = sim.simulate()
        image, est = sim.reconstruct(raw.reshape(3, 5, 256, 256), cutoff=.24, band=(.1, .19))
        np.testing.assert_allclose([[e["px"], e["py"]] for e in est], p, atol=.001)
        phases = np.array([e["phase_rad"] for e in est])
        err = np.angle(np.exp(1j*(phases - sim.PHASES - .31)))
        self.assertLess(abs(err).max(), .15)
        self.assertLess(np.mean((truth-image)**2), .2*np.mean((truth-raw.mean(0))**2))

    def test_invalid_stack(self):
        for a in (np.zeros((15, 32, 32)), np.ones((14, 32, 32)), np.ones((15, 32, 32))):
            with self.assertRaises(ValueError):
                sim.reconstruct(a, cutoff=.24, band=(.1, .19))


if __name__ == "__main__":
    unittest.main()
