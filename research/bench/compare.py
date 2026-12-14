"""Compare pretrained networks on the same two rectified, ground-truthed crops."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    if name.startswith("las2"):
        sys.path.insert(0, str(ROOT / "sources/LiteAnyStereo"))
        from core.models import build_model, load_model_weights

        size = name[-1]
        net = build_model("las2", model_size=size)
        load_model_weights(
            net,
            torch.load(ROOT / f"weights/LAS2_{size.upper()}.pth", map_location="cpu"),
        )
        net.cuda().eval()
        return lambda l, r: net(l, r, max_disp=192, test_mode=True)
    if name in ("raft", "raft_cuda"):
        if name == "raft_cuda":
            sys.path.insert(0, str(ROOT / "sources/RAFT-Stereo/sampler"))
        sys.path.insert(0, str(ROOT / "sources/RAFT-Stereo/core"))
        sys.path.insert(0, str(ROOT / "sources/RAFT-Stereo"))
        from raft_stereo import RAFTStereo

        args = SimpleNamespace(
            hidden_dims=[128] * 3,
            shared_backbone=True,
            mixed_precision=True,
            n_downsample=3,
            n_gru_layers=2,
            slow_fast_gru=True,
            corr_implementation=("reg_cuda" if name == "raft_cuda" else "reg"),
            corr_levels=4,
            corr_radius=4,
            context_norm="batch",
        )
        net = RAFTStereo(args)
        state = torch.load(ROOT / "weights/raftstereo-realtime.pth", map_location="cpu")
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        net.cuda().eval()
        return lambda l, r: -net(l, r, iters=7, test_mode=True)[1]
    sys.path.insert(0, str(ROOT / "sources/Fast-FoundationStereo"))
    from core.foundation_stereo import FastFoundationStereo

    # The original release uses a serialized model object. Accept only the tested file.
    path = ROOT / "weights/20-30-48/model_best_bp2_serialize.pth"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "98b5a9acf39fbfa795025de8cea95ce123daa40f6b6234d719167751024cf692"
    ):
        raise ValueError("Unexpected Fast-FoundationStereo checkpoint")
    net = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    net.args.valid_iters = 4
    net.args.max_disp = 192
    net.cuda().eval()
    return lambda l, r: net(
        l, r, iters=4, test_mode=True, optimize_build_volume="pytorch1"
    )


def crop(im):
    h, w = im.shape[:2]
    y, x = (h - 256) // 2, (w - 448) // 2
    return im[y : y + 256, x : x + 448]


def prepare(scene, w, h):
    folder = ROOT / "data" / scene

    def frame(key):
        rgb = crop(cv2.imread(str(folder / f"{key}.png")))[:, :, ::-1]
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float().contiguous()
        return F.pad(t, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")

    gt = (
        crop(cv2.imread(str(folder / "disp2.png"), cv2.IMREAD_UNCHANGED)).astype(
            "float32"
        )
        / 4
    )
    return (frame("im2"), frame("im6")), gt


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model",
        choices=["las2s", "las2m", "las2l", "las2h", "raft", "raft_cuda", "ffs"],
    )
    args = parser.parse_args()
    run = load(args.model)
    rows = []
    for w, h in [(448, 256), (320, 192), (848, 480)]:
        samples = []
        errors = []
        for scene in ["cones", "teddy"]:
            pair, gt = prepare(scene, w, h)
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=not args.model.startswith("raft")
            ):
                for _ in range(10):
                    run(*pair)
                torch.cuda.synchronize()
                for _ in range(30):
                    start = time.perf_counter()
                    out = run(*pair)
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - start) * 1000)
            disp = out.squeeze().float().cpu().numpy()[:h, :w]
            disp = cv2.resize(disp, (448, 256)) * (448 / w)
            assert np.isfinite(disp).all(), "nonfinite disparity"
            np.save(ROOT / "results" / f"{args.model}_{w}x{h}_{scene}.npy", disp)
            errors.append(np.abs(disp[gt > 0] - gt[gt > 0]))
        err = np.concatenate(errors)
        row = dict(
            model=args.model,
            width=w,
            height=h,
            n=len(samples),
            p50_ms=float(np.median(samples)),
            p95_ms=float(np.percentile(samples, 95)),
            epe_px=float(err.mean()),
            bad2_pct=float(np.mean(err > 2) * 100),
            gt_pixels=int(len(err)),
        )
        print(row, flush=True)
        rows.append(row)
        (ROOT / "results" / f"{args.model}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
