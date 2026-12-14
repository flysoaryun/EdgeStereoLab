"""Export the four original stages from a local upstream checkout."""

import argparse
import hashlib
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--source", type=Path, required=True, help="Upstream CIRNet checkout")
args.add_argument("--weights", type=Path, required=True)
opt = args.parse_args()
if (
    hashlib.sha256(opt.weights.read_bytes()).hexdigest()
    != "fe0e5fe9618a793404fbeea7ed353f0354fd18b92383426c8eb9b70e9a46eddf"
):
    raise ValueError(
        "Expected the general_million_scaling.pth revision documented in README.md"
    )
sys.path.insert(0, str(opt.source.resolve()))
from core import model as cir


def corr(l, r, n):
    w = l.shape[-1]
    p = F.pad(r, (n - 1, 0))
    return torch.cat(
        [
            (l * p[:, :, :, i : i + w]).mean(1, keepdim=True)
            for i in range(n - 1, -1, -1)
        ],
        1,
    )


def up(d, weights, scale_factor=4):
    k = torch.eye(9, device=d.device, dtype=d.dtype).reshape(9, 1, 3, 3)
    return (
        F.interpolate(
            F.conv2d(d, k, padding=1), scale_factor=scale_factor, mode="nearest"
        )
        * weights
    ).sum(1)


import onnxsim, onnx, json


class Encode(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, l, r):
        m = self.m
        images = (torch.cat([l, r], 0) - m.mean) / m.std
        f = m.backbone(images)
        s = m.stem_2(images)
        s4 = m.stem_4(s)
        s8 = m.stem_8(s4)
        a = torch.cat([f[0], s4], 1)
        b = torch.cat([f[1], s8], 1)
        left, right = m.desc(m.conv4x(a)).chunk(2, dim=0)
        x, y = m.desc(m.conv8x(b)).chunk(2, dim=0)
        geom = m.geometry_aggregation(corr(x, y, 24), [a[:1]] + [v[:1] for v in f[1:]])[
            0
        ]
        disp = F.interpolate(
            cir.disparity_regression(F.softmax(geom, 1), 24) * 2, scale_factor=2
        )
        return left, right, geom, disp, a[:1], torch.tanh(m.hnet_8x(b[:1])), s[:1]


class First(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, a, coarse, ev, d):
        m = self.m
        hidden = torch.tanh(m.hnet_4x(a))
        ctx = m.context_zqr_conv_4x(m.cnet_4x(a))
        new, mask, delta = m.coarse_correction(
            hidden, coarse, list(ctx.chunk(3, 1)), ev, d
        )
        return new, ctx, d + delta, mask


class Fine(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, hidden, ctx, ev, d):
        new, mask, delta = self.m.fine_refinement(hidden, list(ctx.chunk(3, 1)), ev, d)
        return new, d + delta, mask


class End(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, stem, mask, d):
        m = self.m
        weights = F.softmax(m.spx_gru(m.spx_2_gru(mask, stem)), 1)
        return up(d * 4, weights).unsqueeze(1)


torch.set_grad_enabled(False)
h, w = 256, 544
folder = Path("build/split544")
folder.mkdir(exist_ok=True, parents=True)
torch.manual_seed(1)
m = cir.CIRNet(iterations=1)
state = torch.load(opt.weights, map_location="cpu", weights_only=True)
m.load_state_dict(state.get("model_state", state), strict=True)
m.eval()
meta = {}


def save(name, mod, ins, outs, args):
    mod.eval()
    out = mod(*args)
    result = out if type(out) == tuple else (out,)
    p = str(folder / (name + ".onnx"))
    torch.onnx.export(
        mod, args, p, input_names=ins, output_names=outs, opset_version=13
    )
    o, ok = onnxsim.simplify(p)
    assert ok
    onnx.save(o, p)
    meta[name] = dict(
        inputs=ins,
        outputs=outs,
        shapes={k: list(v.shape) for k, v in zip(outs, result)},
    )
    print(name, meta[name], flush=True)
    return out


l = torch.rand(1, 3, h, w) * 255
r = l.roll(-15, 3)
x, y, g, d, a, c, s = save(
    "enc",
    Encode(m),
    ["left", "right"],
    ["xl", "xr", "geo", "d0", "a", "coarse", "stem"],
    (l, r),
)
lookup = cir.CompactCorrelationEncoding(x, y, g.unsqueeze(1), 4)
ev = lookup(d)
hidden, ctx, d1, mask = save(
    "first",
    First(m),
    ["a", "coarse", "ev", "d0"],
    ["hidden", "ctx", "d1", "mask"],
    (a, c, ev, d),
)
y1 = save("end", End(m), ["stem", "mask", "d1"], ["disp"], (s, mask, d1))
torch.testing.assert_close(y1, m(l, r), rtol=1e-4, atol=1e-4)
new, d2, mask2 = save(
    "fine",
    Fine(m),
    ["hidden", "ctx", "ev", "d1"],
    ["new", "d2", "mask2"],
    (hidden, ctx, lookup(d1), d1),
)
m.iterations = 2
torch.testing.assert_close(End(m).eval()(s, mask2, d2), m(l, r), rtol=1e-4, atol=1e-4)
(folder / "meta.json").write_text(json.dumps(meta))
