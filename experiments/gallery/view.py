"""Rebuild previews or export one registered point cloud from the depth atlas."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
SCENES = ("wheel", "desk", "glare")


def preview(z):
    colors = np.zeros_like(z)
    valid = z > 0
    colors[valid] = np.log(6 / z[valid]) / np.log(6 / 0.12)
    rgb = cv.applyColorMap(np.uint8(np.clip(colors, 0, 1) * 255), cv.COLORMAP_MAGMA)
    rgb[~valid] = (120, 100, 80)
    return rgb


def points(z):
    h, w = z.shape
    y, x = np.indices(z.shape, dtype=np.float32)
    fx = w / 2 / np.tan(np.deg2rad(87 / 2))
    fy = h / 2 / np.tan(np.deg2rad(58 / 2))
    return np.stack(
        [(x + 0.5 - w / 2) * z / fx, (y + 0.5 - h / 2) * z / fy, z], axis=-1
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", action="store_true")
    p.add_argument(
        "--cloud", choices=sorted(f.stem for f in (ROOT / "depth").glob("*.png"))
    )
    p.add_argument("--scene", choices=SCENES, default="wheel")
    p.add_argument("--max-depth", type=float, default=6.0)
    p.add_argument("--out", type=Path, default=Path("cloud.ply"))
    args = p.parse_args()
    if not (args.preview or args.cloud):
        p.error("Choose --preview or --cloud")
    for f in sorted((ROOT / "depth").glob("*.png")):
        mm = cv.imread(str(f), cv.IMREAD_UNCHANGED)
        if mm.dtype != np.uint16 or mm.shape not in [(240, 1272), (352, 1920)]:
            raise ValueError(f)
        z = mm.astype(np.float32) * 0.001
        if args.preview and not cv.imwrite(str(ROOT / "preview" / f.name), preview(z)):
            raise OSError(f)
        if args.cloud == f.stem:
            depth = np.hsplit(z, 3)[SCENES.index(args.scene)]
            valid = (depth > 0) & (depth <= args.max_depth)
            xyz = points(depth)[valid]
            color = preview(depth)[valid][:, ::-1]
            with args.out.open("w") as out:
                out.write(
                    "ply\nformat ascii 1.0\nelement vertex "
                    + str(len(xyz))
                    + "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
                )
                np.savetxt(
                    out, np.column_stack([xyz, color]), fmt="%.6f %.6f %.6f %d %d %d"
                )
            print(len(xyz), "points", args.out)


if __name__ == "__main__":
    main()
