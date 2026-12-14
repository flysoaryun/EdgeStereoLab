"""Compile for RK3588. Optionally compare the host simulator with FP32 ONNX."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

ROOT = Path(__file__).resolve().parents[1]


def calibration(w, h):
    folder = ROOT / "data" / f"calibration_{w}x{h}"
    folder.mkdir(exist_ok=True)
    pairs = []
    for path in sorted((ROOT / "sources/LiteAnyStereo/assets").glob("Explorer*.png")):
        im = cv2.imread(str(path))
        pairs.append(np.hsplit(im, 2))
    demo = ROOT / "sources/Fast-FoundationStereo/demo_data"
    pairs.append([cv2.imread(str(demo / f"{key}.png")) for key in ("left", "right")])
    lines = []
    for i, pair in enumerate(pairs):
        names = []
        for j, img in enumerate(pair):
            path = folder / f"{i}_{j}.npy"
            rgb = cv2.resize(img, (w, h))[:, :, ::-1]
            np.save(path, rgb.transpose(2, 0, 1)[None].astype("float32"))
            names.append(str(path))
        lines.append(" ".join(names))
    listing = folder / "pairs.txt"
    listing.write_text("\n".join(lines) + "\n")
    return str(listing)


def evaluate(rk, session, w, h):
    sensor_w = 848 if (w, h) == (864, 480) else w
    rows = []
    for scene in ("cones", "teddy"):
        inputs = []
        for name in ("im2", "im6"):
            bgr = cv2.imread(str(ROOT / f"data/{scene}/{name}.png"))
            y, x = (bgr.shape[0] - 256) // 2, (bgr.shape[1] - 448) // 2
            rgb = cv2.resize(bgr[y : y + 256, x : x + 448], (sensor_w, h))[:, :, ::-1]
            if sensor_w != w:
                rgb = np.pad(rgb, ((0, 0), (0, w - sensor_w), (0, 0)), mode="edge")
            inputs.append(
                np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
            )
        ref = session.run(None, dict(zip(["left", "right"], inputs)))[0].squeeze()
        pred = rk.inference(inputs=inputs, data_format=["nchw", "nchw"])[0].squeeze()
        assert (
            pred.shape == ref.shape
            and np.isfinite(pred).all()
            and np.isfinite(ref).all()
        )
        pred, ref = pred[:, :sensor_w], ref[:, :sensor_w]
        delta = np.abs(ref - pred)
        gt = (
            cv2.imread(str(ROOT / f"data/{scene}/disp2.png"), cv2.IMREAD_UNCHANGED)[
                y : y + 256, x : x + 448
            ]
            / 4
        )
        pred_gt = cv2.resize(pred, (448, 256)) * 448 / sensor_w
        err = np.abs(pred_gt[gt > 0] - gt[gt > 0])
        rows.append(
            dict(
                scene=scene,
                sim_vs_onnx_mae_px=float(delta.mean()),
                sim_vs_onnx_p95_px=float(np.percentile(delta, 95)),
                sim_epe_original_px=float(err.mean()),
                sim_bad2_pct=float(100 * (err > 2).mean()),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx", type=Path)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--simulate", action="store_true")
    a = p.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sess = ort.InferenceSession(str(a.onnx), opts, providers=["CPUExecutionProvider"])
    _, _, h, w = sess.get_inputs()[0].shape
    tag = a.onnx.stem + ("_int8" if a.int8 else "")
    rk = RKNN()
    try:
        assert rk.config(target_platform="rk3588", optimization_level=3) == 0
        assert rk.load_onnx(model=str(a.onnx)) == 0
        assert (
            rk.build(
                do_quantization=a.int8, dataset=calibration(w, h) if a.int8 else None
            )
            == 0
        )
        assert rk.export_rknn(str(a.onnx.with_name(tag + ".rknn"))) == 0
        if a.simulate:
            assert rk.init_runtime() == 0
            rows = evaluate(rk, sess, w, h)
            print(rows)
            (ROOT / "results" / f"sim_{tag}.json").write_text(
                json.dumps(rows, indent=2)
            )
    finally:
        rk.release()


if __name__ == "__main__":
    main()
