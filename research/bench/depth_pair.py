"""Compute metric Z from a rectified stereo pair and a static LAS2 ONNX model."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def compute(model, left, right, fx, baseline, cx_delta, width=None):
    if left.shape != right.shape:
        raise ValueError("Left and right images must have the same shape")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    _, _, h, w = sess.get_inputs()[0].shape
    used_w = width or w
    if not 0 < used_w <= w or fx <= 0 or baseline <= 0:
        raise ValueError("Invalid width or calibration")

    def preprocess(im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (used_w, h))
        rgb = cv2.copyMakeBorder(rgb, 0, 0, 0, w - used_w, cv2.BORDER_REPLICATE)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)

    d = sess.run(None, {"left": preprocess(left), "right": preprocess(right)})[
        0
    ].squeeze()[:, :used_w]
    scale_x = used_w / left.shape[1]
    denom = d - cx_delta * scale_x
    valid = np.isfinite(denom) & (denom > 0)
    depth = np.full_like(d, np.nan)
    np.divide(fx * scale_x * baseline, denom, out=depth, where=valid)
    # Example observation: nearest-neighbor subsampling preserves discontinuities.
    clipped = cv2.resize(
        np.minimum(depth, 2.0), (64, 48), interpolation=cv2.INTER_NEAREST
    )
    return d, depth, clipped


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["model", "left", "right", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument(
        "--fx",
        required=True,
        type=float,
        help="rectified focal length in pixels at input image width",
    )
    p.add_argument(
        "--baseline",
        required=True,
        type=float,
        help="positive stereo baseline in meters",
    )
    p.add_argument(
        "--cx-delta",
        type=float,
        default=0,
        help="cx_left minus cx_right at original image width",
    )
    p.add_argument(
        "--content-width",
        type=int,
        help="resize width, before right padding (848 for the 864-wide graph)",
    )
    a = p.parse_args()
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in [a.left, a.right]]
    if any(im is None for im in images):
        p.error("Could not decode input images")
    d, z, obs = compute(a.model, *images, a.fx, a.baseline, a.cx_delta, a.content_width)
    a.out.mkdir(exist_ok=True, parents=True)
    for name, v in [
        ("disparity_px", d),
        ("depth_m", z),
        ("depth_64x48_clipped_m", obs),
    ]:
        np.save(a.out / f"{name}.npy", v)
    print(f"{z.shape} depth in meters, finite fraction {np.isfinite(z).mean():.4f}")
