"""Export the fixed-shape RK3588 graph without a 5-D correlation volume."""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sources/LiteAnyStereo"))
from core.models import build_model, load_model_weights
from core import liteanystereov2 as las
from export_onnx import Wrapper, _context_upsample


def correlation(left, right, levels):
    width = left.shape[-1]
    padded = F.pad(right, (levels - 1, 0, 0, 0))
    planes = []
    for d in range(levels):
        start = levels - 1 - d
        planes.append((left * padded[..., start : start + width]).mean(1, keepdim=True))
    return torch.cat(planes, dim=1)


def row_matmul(left, right, levels):
    # One matrix product per rectified image row, then a constant diagonal gather.
    b, c, h, w = left.shape
    products = left.permute(0, 2, 3, 1) @ right.permute(0, 2, 1, 3)
    x = torch.arange(w, device=left.device).view(w, 1)
    other = x - torch.arange(levels, device=left.device).view(1, levels)
    indices = (x * w + other.clamp_min(0)).flatten()
    selected = (
        products.reshape(b, h, w * w).index_select(2, indices).reshape(b, h, w, levels)
    )
    valid = (other >= 0).to(left.dtype).reshape(1, 1, w, levels)
    return (selected * (valid / c)).permute(0, 3, 1, 2).contiguous()


def band_matmul(left, right, levels):
    # Each output column needs only its preceding disparity candidates.
    # Limit per-block cross products to the matching band, preserving all candidates.
    b, c, h, w = left.shape
    tile = 32
    blocks = (w + tile - 1) // tile
    tail = blocks * tile - w
    span = tile + levels - 1
    padded_right = F.pad(right, (levels - 1, tail))
    left_rows = F.pad(left, (0, tail)).permute(0, 2, 3, 1)
    left_rows = left_rows.reshape(b * h * blocks, tile, c)
    ids = (
        torch.arange(blocks, device=left.device)[:, None] * tile
        + torch.arange(span, device=left.device)[None, :]
    ).flatten()
    right_rows = padded_right.index_select(3, ids).permute(0, 2, 3, 1)
    right_cols = right_rows.reshape(b * h * blocks, span, c).transpose(1, 2)
    products = torch.bmm(left_rows, right_cols)
    col = torch.arange(tile, device=left.device)[:, None]
    d = torch.arange(levels, device=left.device)[None, :]
    diagonals = (col * span + col + levels - 1 - d).flatten()
    valid = products.reshape(b * h * blocks, tile * span).index_select(1, diagonals)
    return (
        (valid.reshape(b, h, blocks * tile, levels)[:, :, :w, :] / c)
        .permute(0, 3, 1, 2)
        .contiguous()
    )


class QuickGELU(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


def replace_gelu(module):
    for key, child in module.named_children():
        if isinstance(child, torch.nn.GELU):
            setattr(module, key, QuickGELU())
        else:
            replace_gelu(child)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", choices=["s", "m", "l"])
    p.add_argument("width", type=int)
    p.add_argument("height", type=int)
    p.add_argument(
        "--activation",
        choices=["original", "quick", "tanh", "fused"],
        default="original",
    )
    p.add_argument("--matmul", action="store_true")
    p.add_argument("--band", action="store_true")
    p.add_argument("--feature-pad", action="store_true")
    a = p.parse_args()
    multiple = 4 if a.feature_pad else 32
    assert a.height % multiple == a.width % multiple == 0
    model = build_model("las2", model_size=a.size)
    load_model_weights(
        model,
        torch.load(ROOT / f"weights/LAS2_{a.size.upper()}.pth", map_location="cpu"),
    )
    model = Wrapper(model.eval(), 192).eval()
    # Verify the rewritten graph against the unchanged model on real pixels.
    import cv2

    def frame(name):
        image = cv2.imread(str(ROOT / f"data/cones/{name}.png"))[:, :, ::-1]
        image = cv2.resize(image, (a.width, a.height))
        return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()

    inputs = (frame("im2"), frame("im6"))
    with torch.inference_mode():
        if a.feature_pad:
            padded = tuple(
                F.pad(t, (0, (-a.width) % 32, 0, (-a.height) % 32), mode="replicate")
                for t in inputs
            )
            fullref = model(*padded)[:, :, : a.height, : a.width]
            from edge_shapes import enable

            enable()
        ref = model(*inputs)
        if a.feature_pad:
            print(
                "feature border change MAE/max px",
                float((ref - fullref).abs().mean()),
                float((ref - fullref).abs().max()),
                flush=True,
            )
        las.build_correlation_volume = row_matmul if a.matmul else correlation
        if a.band:
            las.build_correlation_volume = band_matmul
        las.context_upsample = _context_upsample
        out = model(*inputs)
        print(
            "rewrite max absolute error (px)",
            (ref - out).abs().max().item(),
            flush=True,
        )
        torch.testing.assert_close(ref, out, atol=0.002, rtol=0.0001)
        if a.activation == "quick":
            replace_gelu(model)
        elif a.activation == "fused":
            # k*x*sigmoid(k*x) is SiLU(k*x). Fold the two constant scales
            # into the adjacent affine layers so RKNN can fuse Conv + SiLU.
            replace_gelu(model)
            quick_out = model(*inputs)
            fused = 0
            for seq in model.modules():
                if (
                    isinstance(seq, torch.nn.Sequential)
                    and len(seq) == 4
                    and isinstance(seq[1], torch.nn.BatchNorm2d)
                    and isinstance(seq[2], QuickGELU)
                    and isinstance(seq[3], torch.nn.Conv2d)
                ):
                    seq[1].weight.mul_(1.702)
                    seq[1].bias.mul_(1.702)
                    seq[2] = torch.nn.SiLU()
                    seq[3].weight.div_(1.702)
                    fused += 1
            print("fused blocks", fused, flush=True)
            assert fused > 0 and not any(
                isinstance(x, QuickGELU) for x in model.modules()
            )
            torch.testing.assert_close(
                model(*inputs), quick_out, atol=0.005, rtol=0.0005
            )
        elif a.activation == "tanh":
            for layer in model.modules():
                if isinstance(layer, torch.nn.GELU):
                    layer.approximate = "tanh"
        if a.activation != "original":
            diff = (model(*inputs) - ref).abs()
            print(
                "activation approximation MAE/max px",
                diff.mean().item(),
                diff.max().item(),
                flush=True,
            )
    suffix = "" if a.activation == "original" else "_" + a.activation
    suffix += "_mm" if a.matmul else ""
    suffix += "_edge" if a.feature_pad else ""
    if a.band:
        suffix += "_band"
    dst = ROOT / f"models/las2_{a.size}_{a.width}x{a.height}{suffix}.onnx"
    torch.onnx.export(
        model,
        inputs,
        str(dst),
        opset_version=13,
        input_names=["left", "right"],
        output_names=["disparity"],
        dynamo=False,
    )
    import onnx
    from onnxsim import simplify

    simplified, ok = simplify(str(dst))
    assert ok
    onnx.checker.check_model(simplified)
    onnx.save(simplified, str(dst))
