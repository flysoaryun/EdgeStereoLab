"""Geometry and benchmark checks that run without a board or model files."""

import csv
from pathlib import Path
import unittest

import numpy as np
from runtime.stereo import prepare, crop, metric_depth


class Geometry(unittest.TestCase):
    def test_round_trip(self):
        for width in [424, 520]:
            image = np.arange(240 * width, dtype=np.uint8).reshape(240, width)
            inp = prepare(image)
            self.assertEqual(inp.shape, (256, 544, 3))
            self.assertTrue(inp.flags.c_contiguous)
            np.testing.assert_array_equal(crop(inp[:, :, 2], width), image[:, -424:])

    def test_support(self):
        disp = np.full((240, 424), 20, dtype=np.float32)
        for width in [424, 520]:
            mask = np.ones((240, width), np.uint8)
            z = metric_depth(disp, 40, mask, mask)
            first = 20 if width == 424 else 0
            self.assertTrue(np.isnan(z[:, :first]).all())
            self.assertTrue((z[:, first:] == 2).all())

    def test_invalid(self):
        d = np.full((240, 424), 4, np.float32)
        d[0, 0:3] = [0, -1, np.nan]
        lv = np.ones((240, 520), np.uint8)
        rv = lv.copy()
        lv[0, 96 + 3] = 0
        rv[0, 96 + 4 - 4] = 0
        z = metric_depth(d, 20, lv, rv)
        self.assertTrue(np.isnan(z[0, :5]).all())
        self.assertEqual(z[0, 5], 5)

    def test_reject_shape(self):
        with self.assertRaises(ValueError):
            prepare(np.zeros((240, 425), np.uint8))


class Replay(unittest.TestCase):
    def test_report(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "latency.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for name, n, p50, p95, miss in [
            ("fast", 600, 92.42, 93.92, 0),
            ("strict", 60, 140.74, 142.39, 60),
        ]:
            ms = np.array([float(r["latency_ms"]) for r in rows if r["mode"] == name])
            self.assertEqual(len(ms), n)
            self.assertEqual(int((ms > 100).sum()), miss)
            np.testing.assert_allclose(
                np.percentile(ms, [50, 95]), [p50, p95], atol=0.005
            )


if __name__ == "__main__":
    unittest.main()
