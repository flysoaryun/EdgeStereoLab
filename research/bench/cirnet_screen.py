"""Generate FP16 disparities for the RGB Cones and Teddy screening protocol."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from runtime.stereo import Stereo, crop


def prepare_rgb(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None or image.shape != (375, 450, 3):
        raise ValueError(f"Expected a 450 × 375 color image at {path}")
    center = cv.cvtColor(image[83:291, 1:449], cv.COLOR_BGR2RGB)
    resized = cv.resize(center, (520, 240), interpolation=cv.INTER_LINEAR)
    return cv.copyMakeBorder(resized, 8, 8, 12, 12, cv.BORDER_REPLICATE)


def predict(engine, pair):
    # The historical screening used RGB and scored raw disparity before masking.
    out = np.empty((256, 544), np.float32)
    buffers = (*pair, out, engine.times)
    if engine.lib.frame(engine.ptr, *(v.ctypes.data for v in buffers)):
        raise RuntimeError("RKNN frame failed")
    return crop(out, 520) * 448 / 520


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research/data"))
    parser.add_argument("--mode", choices=["fast", "strict"], default="fast")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    # fb is unused because this benchmark never converts disparity to depth.
    engine = Stereo(mode=args.mode, fb=1.0)
    try:
        for scene in ("cones", "teddy"):
            pair = [prepare_rgb(args.data / scene / f"im{i}.png") for i in (2, 6)]
            results[scene] = predict(engine, pair)
    finally:
        engine.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **results)


if __name__ == "__main__":
    main()
