"""Generate the two-metric board comparison from the screening data."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "data/screen_detail.csv").open() as f:
    rows = {
        r["variant"]: r for r in csv.DictReader(f) if not r["variant"].startswith("gpu")
    }
with (root.parent / "benchmarks/cirnet_screening.csv").open() as f:
    rows.update({r["variant"]: r for r in csv.DictReader(f)})

names = {
    "fast": "CIRNet · 4 updates · Fast FP16",
    "mixed": "CIRNet · 4 updates · Mixed INT8",
    "strict": "CIRNet · 4 updates · Strict FP16",
    "rk_cir4_424": "CIRNet · 4 updates · Original",
    "las": "LAS2-M + context",
    "lasL": "LAS2-L",
    "s2": "S²M²-S · 1 update",
    "lm": "LightStereo-M",
    "sa": "StereoAnything-S",
}


def label(k):
    if k in names:
        return names[k], 640 if k == "las" else 424
    _, m, w = k.split("_")
    name = names.get(m) or "CIRNet · " + m[-1] + (
        " update" if m == "cir1" else " updates"
    )
    return name, int(w)


bottom = 115 + 34 * len(rows)
height = bottom + 54
a = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img">',
    "<title>RK3588S stereo speed and accuracy</title>",
    "<desc>Board throughput and disparity error, sorted by speed. The highlighted row is the default four-update CIRNet Fast FP16 build.</desc>",
    f'<rect width="1000" height="{height}" fill="#f7f5ef" rx="6"/>',
    '<g fill="#242421" font-family="Lato, Arial, sans-serif" font-size="15">',
]


def text(x, y, content, size=15, color="#242421", anchor="start", bold=False):
    weight = 700 if bold else 400
    a.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{content}</text>'
    )


base = float(rows["rk_cir4_424"]["hz"])
fast = float(rows["fast"]["hz"])
accent = "#a73b1a"
text(26, 38, "RK3588S   /   Stereo speed and accuracy", 24, bold=True)
text(
    26,
    67,
    "Six-scene replay speed   ·   Cones and Teddy disparity error",
    16,
    "#56564f",
)
text(974, 35, "CIRNet · 4 updates · 424 × 240", 15, "#575850", "end")
text(
    974,
    67,
    f"{base:.2f} → {fast:.2f} Hz    /    {fast / base:.2f}×",
    23,
    accent,
    "end",
    True,
)
for x, t in [
    (26, "Model"),
    (290, "Output"),
    (405, "Throughput   /   Hz ↑"),
    (728, "Disparity EPE   /   px ↓"),
]:
    text(x, 106, t, 16, bold=True)
for i, (k, r) in enumerate(sorted(rows.items(), key=lambda p: -float(p[1]["hz"]))):
    y = 137 + i * 34
    highlight = k == "fast"
    if highlight or not i % 2:
        bg = "#f9dfcc" if highlight else "#eeece5"
        a.append(f'<rect x="12" y="{y - 22}" width="976" height="32" fill="{bg}"/>')
    if highlight:
        a.append(f'<rect x="12" y="{y - 22}" width="5" height="32" fill="{accent}"/>')
    n, w = label(k)
    color = accent if highlight else "#242421"
    text(26, y, n, color=color, bold=highlight)
    text(290, y, "640 × 352" if w == 640 else "424 × 240", 15, "#575850")
    hz, epe = float(r["hz"]), float(r["epe_px"])
    for x, width, fill in [
        (405, hz * 14, "#bb4827" if hz >= 10 else "#a6a69b"),
        (728, epe * 260, "#454943"),
    ]:
        a.append(
            f'<rect x="{x}" y="{y - 11}" width="{width:.2f}" height="10" rx="3" fill="{fill}"/>'
        )
    text(690, y, f"{hz:.2f}", color=color, anchor="end", bold=highlight)
    text(974, y, f"{epe:.4f}", color=color, anchor="end", bold=highlight)
a.append(f'<path d="M545 116 V{bottom}" stroke="#282822" stroke-dasharray="4 4"/>')
text(545, bottom + 30, "10 Hz", 14, "#575850", "middle")
a.append("</g></svg>")
(root / "figures/screening.svg").write_text("\n".join(a) + "\n")
