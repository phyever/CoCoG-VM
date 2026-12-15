import unittest
import numpy as np
from tools.stimuli.wheel_quality import assess, distances, fidelity
from tools.stimuli.screen_morph_wheels import demos, image_paths
from tempfile import TemporaryDirectory
from pathlib import Path


class WheelTests(unittest.TestCase):
    def setUp(self):
        self.x = dict(demos())["regular"]

    def test_equivalent_inputs(self):
        m, flags, d = assess(self.x)
        self.assertAlmostEqual(m["step_cv"], 0)
        self.assertEqual(flags, [])
        for kind, x in [("distance", d), ("similarity", 1-d)]:
            np.testing.assert_allclose(assess(x, kind)[2], d, atol=1e-12)

    def test_bounds_and_wrap(self):
        x = self.x.copy()
        x[-1] = x[0]
        flags = assess(x, high=.99)[1]
        self.assertIn(("9-0","high_similarity"), [(r["indices"],r["reason"]) for r in flags])
        sim = 1-distances(self.x)[0,1]
        self.assertFalse(assess(self.x, low=sim, high=sim)[1])

    def test_non_neighbor(self):
        self.x[5] = self.x[0]
        self.assertEqual(assess(self.x)[1][0]["indices"], "0-5")

    def test_degenerate(self):
        m, flags, _ = assess(np.ones((10,2)))
        self.assertIsNone(m["step_cv"])
        self.assertIsNone(m["circular_rho"])
        self.assertEqual(len(flags), 45)

    def test_demo_cases(self):
        for name, x in demos():
            flags = assess(x, low=.6, high=.99, outlier_z=3.5)[1]
            self.assertEqual(bool(flags), name != "regular")

    def test_fidelity(self):
        x = self.x[:,:2]
        np.testing.assert_allclose(fidelity(x, x*[1,-1]), [1,-1])

    def test_mixed_image_formats(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(10):
                (root / (str(i) + (".jpg" if i < 6 else ".png"))).write_bytes(b"test")
            self.assertEqual([int(p.stem) for p in next(image_paths(root))[1]], list(range(10)))
            (root/"6.jpg").write_bytes(b"test")
            with self.assertRaises(ValueError):
                list(image_paths(root))
            (root/"6.jpg").write_bytes(b"")
            skipped = {}
            self.assertEqual(list(image_paths(root, skipped)), [])
            self.assertEqual(skipped, {".": ["6.jpg"]})

    def test_bad_inputs(self):
        for x in [np.zeros((10,3)), self.x[:-1], self.x*np.nan]:
            with self.assertRaises(ValueError):
                assess(x)
        for x in [np.ones((10,10)), np.triu(np.ones((10,10)),1)]:
            with self.assertRaises(ValueError):
                assess(x, "distance")
        with self.assertRaises(ValueError):
            assess(self.x, low=.9, high=.6)


if __name__ == "__main__":
    unittest.main()
