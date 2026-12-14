"""Board RAFT benchmark. NPU encoder/ConvGRU, CPU row correlation, lookup and convex upsampling."""

import argparse, ctypes as c, json
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np

cv2.setNumThreads(1)
I = c.c_int
P = c.c_void_p
C = c.c_uint64
lib = c.CDLL(str(Path("raft_blocks.so").resolve()))
lib.blk_open.argtypes = [c.c_char_p, c.POINTER(C)]
lib.blk_meta.argtypes = [C, I, I, c.POINTER(I), c.POINTER(I), c.c_char_p]
lib.blk_run.argtypes = [C, I, c.POINTER(P), c.POINTER(I), I, c.POINTER(P), c.POINTER(I)]
lib.blk_close.argtypes = [C]


def ck(rc):
    if rc:
        raise RuntimeError(f"RKNN error {rc}")


class Block:
    def __init__(self, path, ni, no):
        self.ctx = C()
        ck(lib.blk_open(str(path).encode(), c.byref(self.ctx)))
        self.inputs = []
        self.outputs = []
        for isout, n, meta in [(0, ni, self.inputs), (1, no, self.outputs)]:
            for idx in range(n):
                dims = (I * 4)()
                fmt = I()
                name = c.create_string_buffer(256)
                ck(lib.blk_meta(self.ctx, isout, idx, dims, c.byref(fmt), name))
                meta.append((name.value.decode(), tuple(dims), fmt.value))
        self.buffers = [np.empty(dims, np.float32) for _, dims, _ in self.outputs]

    def __call__(self, *inputs):
        ins = [np.ascontiguousarray(i, dtype=np.float32) for i in inputs]
        for arr, (_, shape, fmt) in zip(ins, self.inputs):
            expected = shape if fmt == 0 else (shape[0], shape[3], shape[1], shape[2])
            if arr.shape != expected:
                raise ValueError((arr.shape, expected, self.inputs))
        ins = [np.ascontiguousarray(arr.transpose(0, 2, 3, 1)) for arr in ins]

        def ptrs(seq):
            return (P * len(seq))(*(i.ctypes.data for i in seq))

        def sizes(seq):
            return (I * len(seq))(*(i.nbytes for i in seq))

        ck(
            lib.blk_run(
                self.ctx,
                len(ins),
                ptrs(ins),
                sizes(ins),
                len(self.buffers),
                ptrs(self.buffers),
                sizes(self.buffers),
            )
        )
        return [
            arr if fmt == 0 else arr.transpose(0, 3, 1, 2)
            for arr, (_, _, fmt) in zip(self.buffers, self.outputs)
        ]

    def close(self):
        ck(lib.blk_close(self.ctx))


def lookup(level, x, i):
    at = x[0, 0, :, :, None] * (2.0**-i) + np.arange(-4, 5, dtype=np.float32)
    lo = np.floor(at).astype(np.int32)
    hi = lo + 1
    frac = at - lo
    size = level.shape[-1]

    def get(idx):
        return np.take_along_axis(level, idx.clip(0, size - 1), axis=-1) * (
            (idx >= 0) & (idx < size)
        )

    return (
        (get(lo) * (1 - frac) + get(hi) * frac)
        .transpose(2, 0, 1)[None]
        .astype("float32")
    )


def infer(pair, blocks, iters):
    encoder, step, last = blocks
    a, b, n0, n1, z0, z1 = encoder(*pair)
    h, w = a.shape[-2:]
    level = np.matmul(a[0].transpose(1, 2, 0), b[0].transpose(1, 0, 2)) / np.sqrt(
        np.float32(a.shape[1])
    )
    levels = [level]
    for _ in range(3):
        v = levels[-1]
        end = (v.shape[-1] // 2) * 2
        levels.append((v[..., :end:2] + v[..., 1:end:2]) * 0.5)
    base = np.arange(w, dtype=np.float32).reshape(1, 1, 1, w)
    flow = np.zeros((1, 2, h, w), np.float32)
    for j in range(iters):
        corr = np.concatenate(
            [lookup(level, base + flow[:, :1], i) for i, level in enumerate(levels)],
            axis=1,
        )
        if j + 1 == iters:
            mask, dx = last(n0, n1, z0, z1, corr, flow)
        else:
            n0, n1, dx = step(n0, n1, z0, z1, corr, flow)
        flow[:, :1] += dx
    logits = mask.reshape(1, 9, 8, 8, h, w)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    padded = np.pad(-flow[0, 0] * 8, 1)
    neighbors = np.stack(
        [padded[i : i + h, j : j + w] for i in range(3) for j in range(3)]
    )
    return (
        (weights * neighbors[None, :, None, None])
        .sum(1)[0]
        .transpose(2, 0, 3, 1)
        .reshape(h * 8, w * 8)
    )


def summary(x):
    return {
        "p50": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "mean": float(np.mean(x)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("width", type=int)
    p.add_argument("height", type=int)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--iters", type=int, default=7)
    args = p.parse_args()
    w, h = args.width, args.height
    uw = 848 if w == 864 else w
    prefix = f"raft_split_{w}x{h}"
    blocks = [
        Block(f"{prefix}_{stage}.rknn", ni, no)
        for stage, ni, no in [("enc", 2, 6), ("step", 6, 3), ("last", 6, 2)]
    ]

    def crop(arr):
        y, x = (arr.shape[0] - 256) // 2, (arr.shape[1] - 448) // 2
        return arr[y : y + 256, x : x + 448]

    def frame(scene, k):
        im = cv2.resize(crop(cv2.imread(f"{scene}/{k}.png")), (uw, h))[:, :, ::-1]
        return np.ascontiguousarray(
            np.pad(im, ((0, 0), (0, w - uw), (0, 0)), mode="edge").transpose(2, 0, 1)[
                None
            ],
            np.float32,
        )

    scenes = ["cones", "teddy"]
    pairs = [tuple(frame(scene, k) for k in ["im2", "im6"]) for scene in scenes]
    try:
        errors = []
        for scene, pair in zip(scenes, pairs):
            out = infer(pair, blocks, args.iters)
            pred = cv2.resize(out[:, :uw], (448, 256)) * 448 / uw
            gt = crop(cv2.imread(f"{scene}/disp2.png", cv2.IMREAD_UNCHANGED)) / 4
            errors.append(np.abs(pred[gt > 0] - gt[gt > 0]))
        error = np.concatenate(errors)
        epe = float(error.mean())
        print("validation EPE", epe, flush=True)
        if not np.isfinite(epe) or epe > 5:
            raise RuntimeError("Disparity validation failed")
        single = []
        dual = []
        for _ in range(args.rounds):
            t0 = perf_counter_ns()
            infer(pairs[0], blocks, args.iters)
            t1 = perf_counter_ns()
            infer(pairs[1], blocks, args.iters)
            t2 = perf_counter_ns()
            single.extend([(t1 - t0) / 1e6, (t2 - t1) / 1e6])
            dual.append((t2 - t0) / 1e6)
        tag = prefix + f"_iter{args.iters}"
        d = dict(
            model=tag,
            core_mask=7,
            single_ms=summary(single),
            two_serial_ms=summary(dual),
            n_pairs=len(single),
            epe_original_px=epe,
            bad2_pct=float((error > 2).mean() * 100),
        )
        print(json.dumps(d))
        Path(tag + "_cores7.json").write_text(json.dumps(d, indent=2))
    finally:
        for block in blocks:
            block.close()
