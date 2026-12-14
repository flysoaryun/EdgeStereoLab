"""Synchronous CIRNet stereo inference for the fixed RK3588 graph."""

import argparse
import ctypes as ct
import os
import time
from pathlib import Path

import cv2 as cv
import numpy as np

H, W = 240, 424


def prepare(image):
    """Keep actual context columns separate from replicated tensor padding."""
    if image.dtype != np.uint8 or image.shape not in ((H, W), (H, W + 96)):
        raise ValueError("Expected rectified uint8 grayscale 424x240 or 520x240")
    pad = (544 - image.shape[1]) // 2
    padded = cv.copyMakeBorder(image, 8, 8, pad, pad, cv.BORDER_REPLICATE)
    return cv.cvtColor(padded, cv.COLOR_GRAY2RGB)


def crop(disp, width):
    start = (544 - width) // 2 + width - W
    return disp[8 : 8 + H, start : start + W]


def metric_depth(d, fb, left_valid, right_valid):
    """Reject unsupported right correspondences using nearest pixel masks."""
    if not np.isfinite(fb) or fb <= 0:
        raise ValueError(
            "Expected positive focal length times baseline in pixel metres"
        )
    y, x = np.indices((H, W), dtype=np.float32)
    x += right_valid.shape[1] - W
    valid = (
        (d > 0)
        & np.isfinite(d)
        & (left_valid[:, -W:] > 0)
        & (cv.remap(right_valid, x - d, y, cv.INTER_NEAREST) > 0)
    )
    return np.divide(fb, d, out=np.full_like(d, np.nan), where=valid)


class Stereo:
    """One instance per caller. Do not run concurrent frames on the same instance."""

    def __init__(self, models="build", mode="fast", *, fb=None, maps=None):
        if mode not in ("fast", "strict") or (fb is None) == (maps is None):
            raise ValueError(
                "Choose fast or strict, and supply exactly one of fb or maps"
            )
        self.maps = None
        if maps is not None:
            with np.load(maps, allow_pickle=False) as archive:
                self.maps = dict(archive)
            fb = self.maps["fb"].item()
        self.fb = float(fb)
        self.lib = ct.CDLL(str(Path(__file__).resolve().with_name("libedge.so")))
        ptr = ct.c_void_p
        self.lib.init_engine.argtypes = [ct.c_char_p, ct.c_int]
        self.lib.init_engine.restype = ptr
        self.lib.frame.argtypes = [ptr] * 5
        self.lib.frame.restype = ct.c_int
        self.lib.destroy.argtypes = [ptr]
        self.lib.destroy.restype = None
        self.ptr = self.lib.init_engine(os.fsencode(models), int(mode == "fast"))
        if not self.ptr:
            raise RuntimeError("Could not initialize RKNN stages")
        self.times = np.empty(11, np.float32)

    def depth(self, left, right):
        if not self.ptr:
            raise RuntimeError("Engine is closed")
        if (
            left.shape != right.shape
            or left.ndim != 2
            or left.dtype != np.uint8
            or right.dtype != np.uint8
        ):
            raise ValueError("Expected equal-sized grayscale uint8 images")
        if self.maps is not None:
            m = self.maps
            left, right = (
                cv.remap(im, m[k + "i"], m[k + "f"], cv.INTER_LINEAR)
                for im, k in ((left, "left"), (right, "right"))
            )
            lv, rv = m["leftv"], m["rightv"]
        else:
            lv = rv = np.ones(left.shape, np.uint8)
        if not (left.shape == right.shape == lv.shape == rv.shape):
            raise ValueError("Inconsistent rectified image or validity mask dimensions")
        out = np.empty((256, 544), np.float32)
        buffers = (prepare(left), prepare(right), out, self.times)
        if self.lib.frame(self.ptr, *(a.ctypes.data for a in buffers)):
            raise RuntimeError("RKNN frame failed")
        return metric_depth(crop(out, left.shape[1]), self.fb, lv, rv)

    def close(self):
        if self.ptr:
            self.lib.destroy(self.ptr)
            self.ptr = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left")
    p.add_argument("right")
    p.add_argument("--mode", choices=["fast", "strict"], default="fast")
    p.add_argument("--models", default="build")
    calibration = p.add_mutually_exclusive_group(required=True)
    calibration.add_argument(
        "--fb", type=float, help="Rectified fx in pixels times baseline in metres"
    )
    calibration.add_argument("--maps", help="OpenCV rectification maps in NPZ format")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--output", type=Path, default=Path("output"))
    args = p.parse_args()
    if args.frames < 1:
        p.error("Expected at least one frame")
    cv.setNumThreads(1)
    pair = [cv.imread(path, cv.IMREAD_GRAYSCALE) for path in (args.left, args.right)]
    if any(im is None for im in pair):
        p.error("Cannot read stereo pair")
    engine = Stereo(args.models, args.mode, fb=args.fb, maps=args.maps)
    try:
        for _ in range(6):
            engine.depth(*pair)
        ms = []
        start = time.perf_counter()
        for _ in range(args.frames):
            t = time.perf_counter()
            z = engine.depth(*pair)
            ms.append(1000 * (time.perf_counter() - t))
        hz = args.frames / (time.perf_counter() - start)
    finally:
        engine.close()
    print(f"{hz:.2f} Hz, p50/p95/p99 (ms)", np.percentile(ms, [50, 95, 99]))
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "depth.npy", z)
    # Log depth from 0.12 to 6 m, near objects are brighter.
    valid = np.isfinite(z)
    color = np.zeros_like(z)
    color[valid] = np.log(6.0 / z[valid]) / np.log(6.0 / 0.12)
    rgb = cv.applyColorMap(np.uint8(np.clip(color, 0, 1) * 255), cv.COLORMAP_MAGMA)
    rgb[~valid] = (120, 100, 80)
    if not cv.imwrite(str(args.output / "preview.png"), rgb):
        raise OSError("Failed to save preview")


if __name__ == "__main__":
    main()
