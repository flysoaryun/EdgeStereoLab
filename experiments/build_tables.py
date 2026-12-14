"""Recreate the public experiment tables using the standard library."""

from pathlib import Path
import csv
import json
import re

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"


def read(name):
    return json.loads((HERE / "records" / f"{name}.json").read_text())


def values(d, keys):
    return [d.get(k) for k in keys.split()]


def table(name, columns, rows):
    cols = columns.split()
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols)
        for r in rows:
            if len(r) != len(cols):
                raise ValueError((name, r))
            writer.writerow([round(v, 6) if isinstance(v, float) else v for v in r])


def baseline():
    cols = "width height n p50_ms p95_ms epe_px bad2_pct gt_pixels"
    table(
        "gpu",
        "variant " + cols,
        ([k] + values(r, cols) for k, d in read("gpu").items() for r in d),
    )
    cols = "sim_vs_onnx_mae_px sim_vs_onnx_p95_px sim_epe_original_px sim_bad2_pct"
    table(
        "simulation",
        "variant scene " + cols,
        (
            [k, v["scene"]] + values(v, cols)
            for k, d in read("simulation").items()
            for v in d
        ),
    )
    rows = []
    for source in ("rknn", "invalid"):
        for k, v in read(source).items():
            rows.append(
                [k, source == "invalid", v["n_pairs"]]
                + values(v["single_ms"], "p50 p95 mean")
                + values(v["two_serial_ms"], "p50 p95")
                + values(v.get("two_parallel_ms", {}), "p50 p95")
                + values(v, "epe_original_px bad2_pct")
            )
    table(
        "rknn",
        "variant failed pairs single_p50_ms single_p95_ms single_mean_ms serial2_p50_ms serial2_p95_ms parallel2_p50_ms parallel2_p95_ms epe_px bad2_pct",
        rows,
    )
    cols = "width height samples p50_ms p95_ms camera_mae_cm"
    timings = read("ir_timing")
    table(
        "ir_host",
        "variant " + cols,
        (
            [k] + values(v, cols)
            for k, a in timings.items()
            if isinstance(a, list)
            for v in a
        ),
    )
    qual = read("ir_quality")["quality"]
    cols = "camera_mae_cm camera_median_cm camera_p95_cm edge_mae_cm overlap_pct n_valid n_edge vs_original_mae_848px"
    table(
        "ir_quality",
        "variant " + cols,
        ([k] + values(v, cols) for k, v in qual.items()),
    )
    rows = []
    for k, v in timings.items():
        if not isinstance(v, dict) or "pipeline_ms" not in v:
            continue
        rows.append(
            [
                k,
                v["width"],
                v["height"],
                *v.get("graph", [None, None]),
                v.get("cores"),
                len(v["samples_ms"]),
                v["hz"],
            ]
            + values(v["pipeline_ms"], "p50 p95")
            + [v.get("over_100ms"), qual.get(k, {}).get("camera_mae_cm")]
        )
    table(
        "ir_board",
        "variant width height graph_w graph_h cores frames hz p50_ms p95_ms over100 camera_mae_cm",
        rows,
    )
    cols = "workers target_hz count delivered hz latency_p95_ms gap_p95_ms"
    table(
        "ir_stream",
        "variant " + cols,
        ([k] + values(v, cols) for k, v in timings.items() if "workers" in v),
    )


def geometry():
    rows = []
    for k, v in read("live").items():
        rows.append(
            [k]
            + values(v, "w h count hz")
            + values(v["cycle_ms"], "p50 p95")
            + values(v.get("processing_ms", {}), "p50 p95")
        )
    table(
        "live",
        "experiment width height n hz cycle_p50_ms cycle_p95_ms process_p50_ms process_p95_ms",
        rows,
    )
    rows = []
    a = read("alignment")
    for k, v in a.items():
        if k.startswith("edge_live_rate_"):
            rows.append(
                [
                    k.removeprefix("edge_live_rate_"),
                    v["n"],
                    v["hz"],
                    *values(v["cycle_ms"], "p50 p95"),
                ]
            )
    table("vertical", "variant n hz p50_ms p95_ms", rows)
    rows = []
    f = read("fov")
    for scene, methods in f["d435_fov_summary"].items():
        for method, runs in methods.items():
            for margin, v in runs.items():
                rows.append(
                    [scene, method, margin]
                    + values(
                        v,
                        "unknown_pct bottom_unknown lr_pass_frame_pct lr_pass_valid_pct sparse_n sparse_d50_cm",
                    )
                )
    table(
        "margin",
        "scene model margin_px unknown_pct bottom_unknown lr_pass_frame_pct lr_pass_valid_pct sparse_n sparse_d50_cm",
        rows,
    )
    rows = []
    for k, v in f["quality"].items():
        for m in ["las2l", "raft"]:
            z = v[m][0] or {}
            rows.append(
                [k, m]
                + values(v, "horizontal_fov common_n extra_n")
                + values(z, "med p90")
            )
    table(
        "focal",
        "case model hfov_deg common_n extra_n common_median_cm common_p90_cm",
        rows,
    )
    b = read("bottom")
    rows = []
    for k, v in b["floor_native_board424_speed"].items():
        q = b["floor_native_board424_quality"]["wheel"][k]
        rows.append(
            [k]
            + values(v, "n hz median_ms p95_ms over100")
            + values(q, "bottom_cm coverage left_48_cols_coverage")
        )
    table(
        "bottom",
        "variant n hz p50_ms p95_ms over100 wheel_bottom_cm wheel_coverage wheel_left48_coverage",
        rows,
    )
    rows = []
    for scene, d in b["floor_native_metrics"].items():
        for m in ["baseline", "floor", "raft"]:
            rows.append([scene, m] + d[m])
    table(
        "profile",
        "scene variant row320_cm row400_cm row448_cm row464_cm row479_cm",
        rows,
    )


def optimizations():
    t = read("tiling")
    rows = []
    for k, v in t.items():
        if not re.fullmatch("[LM][0-9]+.*_[0-9]+", k):
            continue
        name = k.rsplit("_", 1)[0]
        q = t["checked"][name]
        rows.append(
            [name]
            + values(v, "n hz median_ms p95_ms max_ms over100")
            + values(q, "epe edge_bad2_pct coverage_pct")
            + values(q.get("outer", {}), "epe edge_bad2_pct")
        )
    table(
        "las_tiles",
        "variant n hz p50_ms p95_ms max_ms over100 epe_px edge_bad2_pct coverage_pct outer_epe_px outer_edge_bad2_pct",
        rows,
    )
    rows = []
    for k, v in read("s2_host")["timings"].items():
        rows.append(
            [k, v["w"], v["h"], v["iters"], v["margin"]]
            + values(v["eager"], "ms p95")
            + values(v["graph"], "ms p95")
            + values(v, "epe edge_bad2")
        )
    table(
        "s2_gpu",
        "variant width height refine margin eager_ms eager_p95_ms graph_ms graph_p95_ms epe_px edge_bad2_pct",
        rows,
    )
    rows = []
    for k, v in read("s2_rewrite")["results"].items():
        rows.append(
            ["rewrite", k, 6]
            + values(v, "hz median_ms p95_ms")
            + values(v["scores"], "epe edge_bad2")
        )
    for k, v in read("mali")["measurements"].items():
        rows.append(
            ["mali", k] + values(v, "n hz p50_ms p95_ms") + values(v["gt"], "epe edge")
        )
    table("s2_board", "round variant n hz p50_ms p95_ms epe_px edge_bad2_pct", rows)
    rows = []
    for k, v in read("s2_scale")["scores"].items():
        rows.append(
            [k, v["w"], v["h"], v["margin"], *v["net"]]
            + values(v, "n hz p50_ms p95_ms over100")
            + values(v["gt"], "epe edge")
            + values(v["outer"], "epe edge")
        )
    table(
        "s2_scale",
        "variant width height margin net_w net_h n hz p50_ms p95_ms over100 epe_px edge_bad2_pct outer_epe_px outer_edge_bad2_pct",
        sorted(rows, key=lambda r: r[1]),
    )
    rows = []
    for k, v in read("cir_pipeline").items():
        if k.startswith("timed_"):
            rows.append(
                [k]
                + values(v, "width n rate hz")
                + [v["age"][0], v["age"][1], v["age"][-1], v["gap"][0]]
            )
    table(
        "cir_pipeline",
        "variant width n requested_hz delivered_hz age_p50_ms age_p95_ms age_max_ms gap_p50_ms",
        rows,
    )
    rows = []
    for k, v in read("cir_fast").items():
        if "stage_ms" in v:
            rows.append([k] + values(v, "n hz p50 p95 worst over100") + v["stage_ms"])
    table(
        "cir_fast",
        "variant n hz p50_ms p95_ms worst_ms over100 encoder_ms unpack_ms lookup1_ms npu1_ms lookup2_ms npu2_ms lookup3_ms npu3_ms lookup4_ms npu4_ms lift_ms",
        rows,
    )
    c = read("cir_103")
    cols = list(dict.fromkeys(k for row in c["frames"] for k in row))
    table(
        "cir_103", " ".join(cols), (values(row, " ".join(cols)) for row in c["frames"])
    )
    table(
        "screen_detail",
        "variant epe_px bad2_pct edge_bad2_pct bottom_epe_px valid_pct hz n p50_ms p95_ms worst_ms over100 desk_cm wheel_cm shoe_cm",
        (
            [k]
            + values(v, "epe bad2 edge lower valid hz n p50 p95 worst over100")
            + [v.get(s, {}).get("median") for s in ["desk", "wheel", "shoe"]]
            for k, v in read("screen")["scores"].items()
        ),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    baseline()
    geometry()
    optimizations()
