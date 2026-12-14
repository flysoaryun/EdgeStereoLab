"""Plot the README figures from measured depths and timings.

Run from the project root with python -m experiments.readme_figures.
Requires Pillow, NumPy, OpenCV, Lato and DejaVu Sans Mono.
"""

import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gallery.view import SCENES, points, preview

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments"
OUT = ROOT / "docs"
PAPER = "#f7f5ef"
TEXT = "#242421"
MUTED = "#5c5c55"
RED = "#b5381c"


def font(size, weight="Bold"):
    return ImageFont.truetype(
        "DejaVuSansMono.ttf" if weight == "Mono" else f"Lato-{weight}.ttf", size
    )


def label(d, x, y, s, size, color=TEXT, weight="Bold", anchor="lm"):
    d.text((x, y), s, font=font(size, weight), fill=color, anchor=anchor)


def depths(key):
    mm = cv.imread(
        str(DATA / "gallery" / "depth" / (key + ".png")), cv.IMREAD_UNCHANGED
    )
    return np.hsplit(mm.astype(np.float32) * 0.001, 3)


def cover(stats):
    # A perspective projection of the released under-desk point cloud, with a z-buffer.
    z = depths("fast")[SCENES.index("desk")]
    x, y, _ = points(z).transpose(2, 0, 1)
    az, el = np.deg2rad([14, -12])
    u = x * np.cos(az) + (z - 0.42) * np.sin(az)
    v = -x * np.sin(az) + (z - 0.42) * np.cos(az)
    h = y * np.cos(el) + v * np.sin(el)
    dist = 0.64 + v * np.cos(el) - y * np.sin(el)
    w, H = 1760, 492
    i = np.rint(1260 + 440 * u / dist).astype(int)
    j = np.rint(260 + 440 * h / dist).astype(int)
    ok = (z > 0) & (z < 6) & (dist > 0) & (i > 690) & (i < w) & (j >= 0) & (j < H)
    px = i[ok]
    py = j[ok]
    # Map camera depth to warm foreground and cool background tones on the cover.
    paper = np.array([247, 245, 239], dtype=np.float32)
    stops_m = np.array([0.15, 0.26, 0.48, 0.80, 1.70, 5.60])
    palette = np.array(
        [
            [231, 162, 75],
            [227, 121, 69],
            [203, 82, 62],
            [54, 78, 129],
            [35, 106, 152],
            [86, 161, 172],
        ]
    )
    log_z = np.log(z[ok])
    ink = np.column_stack([np.interp(log_z, np.log(stops_m), c) for c in palette.T])
    screen = np.zeros((H, w, 3), np.float32)
    depth = np.full((H, w), np.inf, np.float32)
    np.minimum.at(depth, (py, px), dist[ok])
    front = dist[ok] <= depth[py, px]
    screen[py[front], px[front]] = paper - ink[front]
    dots = cv.dilate(screen, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    rgb = paper - (dots * 0.69 + screen * 0.31)
    img = Image.fromarray(rgb.astype("uint8"))
    d = ImageDraw.Draw(img)
    for cx in [83, 118]:
        d.ellipse((cx - 14, 65, cx + 14, 93), outline=RED, width=6)
    label(d, 156, 81, "RK3588S   /   STEREO DEPTH", 26, TEXT, "Mono")
    title = font(115, "Black")
    d.text((65, 186), "EdgeStereoLab", font=title, fill=TEXT, anchor="lm")
    label(d, 72, 274, "CIRNet FP16   ·   4 refinement steps", 34, MUTED, "Regular")
    d.line((72, 331, 818, 331), fill="#bfbdb3", width=2)
    for pos, number, unit, caption in [
        (72, f"{stats['hz']:.2f}", "Hz", "Throughput"),
        (337, f"{stats['p50']:.2f}", "ms", "Median latency"),
        (625, "424 × 240", "", "Depth output"),
    ]:
        label(d, pos, 395, number, 45, RED if unit == "Hz" else TEXT, "Heavy")
        if unit:
            label(
                d,
                pos + font(45, "Heavy").getlength(number) + 10,
                400,
                unit,
                29,
                RED if unit == "Hz" else TEXT,
            )
        label(d, pos, 444, caption, 25, MUTED, "Regular")
    img.save(OUT / "overview.png")


def grid(file, rows):
    cell = 424
    start = 265
    width = start + 3 * cell + 2 * 10 + 24
    height = 74 + len(rows) * 250 + 102
    canvas = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(canvas)
    for k, scene in enumerate(["Chair wheels", "Under the desk", "Glare on a target"]):
        label(d, start + k * 434 + 212, 36, scene, 28, TEXT, "Bold", "mm")
    for n, (key, name, subtitle, hz) in enumerate(rows):
        y = 74 + n * 250
        if key == "left":
            # Same 424-column evaluation window as the predictions.
            arrays = [
                cv.imread(
                    str(ROOT / "samples" / scene / "left.png"), cv.IMREAD_GRAYSCALE
                )[:, -cell:]
                for scene in SCENES
            ]
        else:
            arrays = [preview(x)[:, :, ::-1] for x in depths(key)]
        native = arrays[0].shape[:2]
        for col, a in enumerate(arrays):
            tile = Image.fromarray(a)
            if native != (240, 424):
                tile = tile.resize((cell, 240), Image.Resampling.NEAREST)
            canvas.paste(tile, (start + col * 434, y))
        if key == "fast":
            d.rectangle((0, y, 6, y + 239), fill=RED)
            label(d, 27, y + 24, "DEFAULT", 18, RED, "Heavy")
        label(d, 27, y + 64, name, 28, TEXT, "Heavy")
        label(d, 27, y + 101, subtitle, 22, MUTED, "Regular")
        if hz:
            label(d, 27, y + 146, f"{hz:.2f} Hz", 32, RED, "Heavy")
        label(d, 27, y + 186, f"{native[1]} × {native[0]}", 22, MUTED, "Mono")
    y = height - 71
    label(d, 27, y + 13, "Depth  /  m", 25, TEXT)
    total = 944
    scale = np.exp(np.linspace(np.log(0.12), np.log(6.0), total))
    strip = preview(np.tile(scale, (19, 1)))[:, :, ::-1]
    canvas.paste(Image.fromarray(strip), (start, y))
    for v in [0.12, 0.25, 0.5, 1, 2, 4, 6]:
        x = start + round(np.log(v / 0.12) / np.log(50) * (total - 1))
        label(d, x, y + 43, str(v), 21, MUTED, "Mono", "mm")
    d.rounded_rectangle((1309, y, 1341, y + 32), 4, fill=(80, 100, 120))
    label(d, 1357, y + 16, "Invalid", 25, MUTED)
    canvas.save(OUT / file)


def aperture():
    """Compare depth medians in the opening and a nearby patch of the board."""
    # Half-open boxes on the 424 x 240 LEFT output grid, after context removal.
    boxes = [(291, 8, 304, 22), (291, 39, 304, 51)]
    entries = [
        ("left", "Left image", ""),
        ("fast", "Fast FP16", "RK3588S"),
        ("mixed", "Mixed INT8", "RK3588S"),
        ("rk_cir4_640", "CIRNet", "RK3588S"),
        ("gpu_raft_424", "RAFT-Stereo", "GPU"),
        ("gpu_s2_424", "S²M²-S", "GPU"),
    ]
    plot = Image.new("RGB", (1520, 750), PAPER)
    d = ImageDraw.Draw(plot)
    rows = []
    for index, (key, name, device) in enumerate(
        entries
        + [
            ("rk_cir4_424", "Original FP16", "RK3588S"),
            ("gpu_cir4_424", "CIRNet", "GPU"),
            ("gpu_cir4_640", "CIRNet", "GPU"),
        ]
    ):
        x0, y0 = 20 + (index % 3) * 500, 63 + (index // 3) * 363
        if key == "left":
            rgb = cv.imread(
                str(ROOT / "samples" / "glare" / "left.png"), cv.IMREAD_GRAYSCALE
            )[:, -424:]
            caption = "A   Opening                 B   Board"
        else:
            mm = np.hsplit(
                cv.imread(
                    str(DATA / "gallery" / "depth" / (key + ".png")),
                    cv.IMREAD_UNCHANGED,
                ),
                3,
            )[2]
            y, x = np.indices(mm.shape)
            x = (x + 0.5) * 424 / mm.shape[1]
            y = (y + 0.5) * 240 / mm.shape[0]
            patches = [
                mm[(x >= l) & (x < r) & (y >= t) & (y < b)] for l, t, r, b in boxes
            ]
            assert all(a.size and np.all(a > 0) for a in patches)
            a, b = [float(np.median(p)) for p in patches]
            rows.append(
                [
                    key,
                    mm.shape[1],
                    mm.shape[0],
                    patches[0].size,
                    patches[1].size,
                    a,
                    b,
                    a - b,
                ]
            )
            if index >= 6:
                continue
            caption = f"A   {a / 10:.1f} cm                B   {b / 10:.1f} cm"
            rgb = preview(mm.astype(np.float32) * 0.001)[:, :, ::-1]
        h, w = rgb.shape[:2]
        label(d, x0, y0 - 31, name, 28, TEXT, "Heavy")
        label(d, x0 + 480, y0 - 31, f"{device}   {w} × {h}", 22, MUTED, "Regular", "rm")
        # Show the same rays at each native resolution. Only the plots are resampled.
        tile = Image.fromarray(rgb).resize(
            (480, 258),
            Image.Resampling.NEAREST,
            box=(216 * w / 424, 0, 376 * w / 424, 86 * h / 240),
        )
        plot.paste(tile, (x0, y0))
        if key == "left":
            for letter, (l, t, r, b) in zip("AB", boxes):
                u, v = x0 + 3 * (l - 216), y0 + 3 * t
                d.rectangle(
                    (u - 3, v - 3, u + 3 * (r - l) + 2, v + 3 * (b - t) + 2),
                    outline="white",
                    width=6,
                )
                d.rectangle(
                    (u - 2, v - 2, u + 3 * (r - l) + 1, v + 3 * (b - t) + 1),
                    outline=RED,
                    width=3,
                )
                d.rectangle((u - 40, v, u - 6, v + 35), fill=RED)
                label(d, u - 23, v + 17, letter, 23, "white", "Heavy", "mm")
        label(d, x0 + 240, y0 + 289, caption, 25, TEXT, "Bold", "mm")
    plot.save(OUT / "opening.png")
    with (DATA / "opening.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "variant",
                "width",
                "height",
                "opening_n",
                "board_n",
                "opening_median_mm",
                "board_median_mm",
                "difference_mm",
            ]
        )
        out.writerows(rows)


def main():
    aperture()
    data = lambda name: json.loads((DATA / "records" / f"{name}.json").read_text())
    fast = data("cir_fast")["measured_fast_600"]
    mixed = data("cir_pipeline")["timed_qqqf_424_7_0_300"]
    cover(fast)
    default = ("fast", "CIRNet", "4 updates · Fast FP16", fast["hz"])
    grid(
        "cirnet.png",
        [
            ("left", "Left image", "Rectified crop", None),
            default,
            ("mixed", "CIRNet", "4 updates · Mixed INT8", mixed["hz"]),
        ],
    )
    names = {
        "rk_cir0_424": ("CIRNet", "0 updates"),
        "rk_sa_424": ("LightStereo-S", "StereoAnything"),
        "lasL": ("LAS2-L", "3 strips"),
        "rk_lm_424": ("LightStereo-M", "SceneFlow"),
        "las": ("LAS2-M", "Extra context"),
    }
    with (DATA / "data/screen_detail.csv").open() as f:
        screening = [
            (r["variant"], float(r["hz"]))
            for r in csv.DictReader(f)
            if not r["variant"].startswith("gpu_") and float(r["hz"]) > 10
        ]
    assert {k for k, _ in screening} == set(names)
    baselines = [(k, *names[k], hz) for k, hz in sorted(screening, key=lambda t: -t[1])]
    grid("over10.png", [default, *baselines])


if __name__ == "__main__":
    main()
