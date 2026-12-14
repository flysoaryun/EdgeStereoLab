"""Generate the two-metric board comparison from the screening data."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "data/screen_detail.csv").open() as f:
    rows = {
        r["variant"]: r for r in csv.DictReader(f) if not r["variant"].startswith("gpu")
    }
names = {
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


a = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 650" role="img"><title>Original RK3588S model screening</title><desc>Configuration throughput and mean absolute disparity error on two crops. Later FP16 improvements are separate.</desc><rect width="1000" height="650" fill="#f7f5ef" rx="6"/><g fill="#242421" font-family="Lato, Arial, sans-serif" font-size="15">'
]


def text(x, y, content, size=15, color="#242421", anchor="start"):
    a.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{content}</text>'
    )


text(26, 38, "RK3588S   /   Stereo model screening", 24)
text(
    26,
    66,
    "Cones and Teddy EPE   ·   board replay speed before CIRNet optimization",
    16,
    "#56564f",
)
for x, t in [
    (26, "Model"),
    (248, "Output"),
    (385, "Throughput   /   Hz ↑"),
    (730, "Disparity EPE   /   px ↓"),
]:
    text(x, 106, t, 16)
for i, (k, r) in enumerate(sorted(rows.items(), key=lambda p: -float(p[1]["hz"]))):
    y = 137 + i * 34
    if not i % 2:
        a.append(f'<rect x="12" y="{y - 22}" width="976" height="32" fill="#eeece5"/>')
    n, w = label(k)
    text(26, y, n)
    text(248, y, "640 × 352" if w == 640 else "424 × 240", 15, "#575850")
    hz, epe = float(r["hz"]), float(r["epe_px"])
    for x, width, color in [
        (385, hz * 15, "#c24324" if hz >= 10 else "#a6a69b"),
        (730, epe * 260, "#454943"),
    ]:
        a.append(
            f'<rect x="{x}" y="{y - 11}" width="{width:.2f}" height="10" rx="3" fill="{color}"/>'
        )
    text(688, y, f"{hz:.2f}", 15, anchor="end")
    text(967, y, f"{epe:.3f}", 15, anchor="end")
a.append('<path d="M535 116 V595" stroke="#282822" stroke-dasharray="4 4"/>')
text(535, 626, "10 Hz", 14, "#575850", "middle")
a.append("</g></svg>")
(root / "figures/screening.svg").write_text("\n".join(a) + "\n")
