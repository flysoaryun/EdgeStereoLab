"""Validate archived metrics and image formats without a GPU or NPU."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

from experiments import build_tables
from experiments.gallery.view import points, preview

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Archive(unittest.TestCase):
    def test_rebuild(self):
        with TemporaryDirectory() as tmp, patch.object(build_tables, "OUT", Path(tmp)):
            build_tables.baseline()
            build_tables.geometry()
            build_tables.optimizations()
            files = list(Path(tmp).glob("*.csv"))
            self.assertEqual(len(files), 21)
            for f in files:
                self.assertEqual(
                    f.read_bytes(), (EXP / "data" / f.name).read_bytes(), f.name
                )

    def test_screen(self):
        original = rows(ROOT / "benchmarks/screening.csv")
        detail = rows(EXP / "data/screen_detail.csv")
        self.assertEqual(len(original), len(detail))
        self.assertEqual(len(detail), 36)
        for r in original:
            match = [
                s
                for s in detail
                if abs(float(s["hz"]) - float(r["hz"])) < 0.00006
                and abs(float(s["epe_px"]) - float(r["epe_px"])) < 0.00006
            ]
            self.assertEqual(len(match), 1, r["model"])
            for col in ["p50_ms", "p95_ms", "edge_bad2_pct"]:
                self.assertAlmostEqual(
                    float(match[0][col]), float(r[col]), delta=0.00006
                )
            self.assertEqual(float(match[0]["n"]), float(r["frames"]))

    def test_optimized_screening(self):
        variants = rows(ROOT / "benchmarks/cirnet_screening.csv")
        self.assertCountEqual(
            [r["variant"] for r in variants], ["fast", "strict", "mixed"]
        )
        timings = {
            row["variant"]: row
            for source in ("cir_fast", "cir_pipeline")
            for row in rows(EXP / "data" / f"{source}.csv")
        }
        chart = (EXP / "figures/screening.svg").read_text()
        for r in variants:
            run = timings[r["timing_run"]]
            self.assertEqual(run["n"], r["frames"])
            self.assertEqual(run.get("hz", run.get("delivered_hz")), r["hz"])
            self.assertIn(f">{float(r['hz']):.2f}</text>", chart)
            self.assertIn(f">{float(r['epe_px']):.4f}</text>", chart)
        self.assertIn("CIRNet · 4 updates · Fast FP16", chart)
        self.assertIn("CIRNet · 4 updates · Original", chart)

    def test_study(self):
        frames = rows(EXP / "data/cir_103.csv")
        self.assertEqual(
            Counter(f["group"] for f in frames), {"A1": 27, "FOD": 55, "MB": 21}
        )
        self.assertEqual(len({f["id"] for f in frames}), 103)
        baseline = {s["scene"]: s for s in rows(ROOT / "benchmarks/middlebury.csv")}
        for item in frames:
            if item["group"] == "MB":
                b = baseline[item["id"][1:]]
                self.assertAlmostEqual(
                    float(item["ffff_epe_mean"]),
                    float(b["original_fp16_epe_px"]),
                    delta=0.000002,
                )

    def test_atlas(self):
        gallery = EXP / "gallery"
        variants = set(
            json.loads((EXP / "records/screen.json").read_text())["scores"]
        ) | {"fast", "mixed"}
        self.assertEqual(variants, {p.stem for p in (gallery / "depth").glob("*.png")})
        for name in variants:
            im = cv.imread(str(gallery / "depth" / f"{name}.png"), cv.IMREAD_UNCHANGED)
            self.assertEqual(im.dtype, np.uint16)
            self.assertIn(im.shape, [(240, 1272), (352, 1920)])
            rgb = cv.imread(str(gallery / "preview" / f"{name}.png"))
            np.testing.assert_array_equal(preview(im.astype(np.float32) * 0.001), rgb)
        cloud = points(np.ones((240, 424), np.float32))
        np.testing.assert_allclose(cloud[0, 0, :2], -cloud[-1, -1, :2])
        self.assertEqual(cloud[0, 0, 2], 1.0)


if __name__ == "__main__":
    unittest.main()
