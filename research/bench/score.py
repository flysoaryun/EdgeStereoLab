"""Score a saved screening run against Cones and Teddy at original pixel scale."""

from pathlib import Path
import numpy as np
import cv2 as cv
import argparse

root = Path(__file__).resolve().parents[1]


def score(data, ext=False):
    errs = []
    edges = []
    bottom = []
    for s in ["cones", "teddy"]:
        img = cv.imread(str(root / "data" / s / "disp2.png"), -1).astype("f") / 4
        h, w = img.shape
        gt = img[h // 2 - 104 : h // 2 + 104, w // 2 - 224 : w // 2 + 224]
        y, x = np.indices(gt.shape, dtype="f")
        d = data[s][:, 96:] if ext else data[s]
        height, width = d.shape
        pred = cv.remap(
            d,
            (x + 0.5 - 448) * ((width + round(width * 192 / 848)) / 448) + width - 0.5,
            (y + 0.5) * height / 208 - 0.5,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        valid = (gt > 0) & (x >= 84) & (x < 443) & (y >= 5) & (y < 203)
        kernel = np.ones((5, 5), "uint8")
        lo = cv.erode(gt, kernel)
        hi = cv.dilate(gt, kernel)
        err = abs(pred - gt)
        errs.append(err[valid])
        edges.append(err[valid & (hi - lo > 3) & (lo > 0)])
        bottom.append(err[valid & (y >= 166)])
    err = np.concatenate(errs)
    edge = np.concatenate(edges)
    return dict(
        epe=float(np.mean(err)),
        edge=float(100 * np.mean(edge > 2)),
        bad2=float(100 * np.mean(err > 2)),
        lower=float(np.mean(np.concatenate(bottom))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arrays",
        help="NPZ with cones and teddy disparity arrays already in original pixel units",
    )
    parser.add_argument(
        "--extra96",
        action="store_true",
        help="Discard an included left margin of 96 pixels",
    )
    args = parser.parse_args()
    with np.load(args.arrays, allow_pickle=False) as run:
        print(score(run, args.extra96))
