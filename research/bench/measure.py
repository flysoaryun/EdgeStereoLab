import argparse
import ctypes as c
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re
from time import perf_counter_ns
import numpy as np
import cv2

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument(
    "--parallel", action="store_true", help="Use two contexts on cores 0 and 1"
)
parser.add_argument("--profile", action="store_true")
parser.add_argument("--cores", type=int, default=7)
parser.add_argument("--rounds", type=int, default=30)
args = parser.parse_args()
if args.profile:
    os.environ["DEPTH_PROFILE"] = "1"
w, h = map(int, re.search(r"_(\d+)x(\d+)", args.model.stem).groups())
content_w = 848 if w == 864 else w
lib = c.CDLL(str(Path("rk_runner.so").resolve()))
lib.setup.argtypes = [c.c_char_p, c.c_int, c.POINTER(c.c_uint64)]
lib.infer.argtypes = [c.c_uint64, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p]
lib.close_model.argtypes = [c.c_uint64]
cv2.setNumThreads(1)


def check(code):
    if code:
        raise RuntimeError(f"RKNN return code {code}")


def frame(scene, key):
    bgr = cv2.imread(f"{scene}/{key}.png")
    y, x = (bgr.shape[0] - 256) // 2, (bgr.shape[1] - 448) // 2
    rgb = cv2.cvtColor(
        cv2.resize(bgr[y : y + 256, x : x + 448], (content_w, h)), cv2.COLOR_BGR2RGB
    )
    return cv2.copyMakeBorder(rgb, 0, 0, 0, w - content_w, cv2.BORDER_REPLICATE)


pairs = [
    tuple(frame(scene, key) for key in ["im2", "im6"]) for scene in ["cones", "teddy"]
]
ctx = c.c_uint64()
check(
    lib.setup(
        str(args.model).encode(), 1 if args.parallel else args.cores, c.byref(ctx)
    )
)
contexts = [ctx, ctx]
pool = None
if args.parallel:
    other = c.c_uint64()
    check(lib.setup(str(args.model).encode(), 2, c.byref(other)))
    contexts[1] = other
    pool = ThreadPoolExecutor(max_workers=2)
outs = [np.empty((h, w), np.float32) for _ in pairs]


def run(i):
    left, right = pairs[i]
    check(
        lib.infer(
            contexts[i], left.ctypes.data, right.ctypes.data, w * h, outs[i].ctypes.data
        )
    )


def summary(x):
    return dict(
        p50=float(np.median(x)), p95=float(np.percentile(x, 95)), mean=float(np.mean(x))
    )


try:
    for _ in range(3):
        run(0)
        run(1)
    single, dual = [], []
    for _ in range(args.rounds):
        start = perf_counter_ns()
        run(0)
        mid = perf_counter_ns()
        run(1)
        end = perf_counter_ns()
        single.extend([(mid - start) / 1e6, (end - mid) / 1e6])
        dual.append((end - start) / 1e6)
    concurrent = []
    if pool:

        def joint():
            futures = [pool.submit(run, i) for i in range(2)]
            for future in futures:
                future.result()

        for _ in range(4):
            joint()
        for _ in range(args.rounds):
            start = perf_counter_ns()
            joint()
            concurrent.append((perf_counter_ns() - start) / 1e6)
    errors = []
    for scene, out in zip(["cones", "teddy"], outs):
        assert np.isfinite(out).all() and out.std() > 0.01, "invalid output"
        gt = cv2.imread(f"{scene}/disp2.png", cv2.IMREAD_UNCHANGED)
        y, x = (gt.shape[0] - 256) // 2, (gt.shape[1] - 448) // 2
        gt = gt[y : y + 256, x : x + 448].astype(np.float32) / 4
        pred = cv2.resize(out[:, :content_w], (448, 256)) * (448 / content_w)
        errors.extend(np.abs(gt[gt > 0] - pred[gt > 0]))
    row = dict(
        model=args.model.stem,
        core_mask=args.cores,
        n_pairs=len(single),
        single_ms=summary(single),
        two_serial_ms=summary(dual),
        epe_original_px=float(np.mean(errors)),
        bad2_pct=float(np.mean(np.array(errors) > 2) * 100),
    )
    suffix = f"cores{args.cores}"
    if args.parallel:
        row.update(
            core_mask=[1, 2],
            two_parallel_ms=summary(concurrent),
            parallel_deadlines_missed_100ms=sum(x > 100 for x in concurrent),
            parallel_max_ms=max(concurrent),
            parallel_rounds=len(concurrent),
        )
        suffix = "parallel"
    print(json.dumps(row), flush=True)
    if args.profile:
        lib.perf_detail.argtypes = [c.c_uint64]
        lib.perf_detail.restype = c.c_char_p
        detail = lib.perf_detail(ctx)
        if not detail:
            raise RuntimeError("Detailed profile unavailable")
        Path(f"{args.model.stem}.profile.txt").write_bytes(detail)
    else:
        Path(f"{args.model.stem}_{suffix}.json").write_text(json.dumps(row, indent=2))
finally:
    if pool:
        pool.shutdown()
        lib.close_model(contexts[1])
    lib.close_model(ctx)
