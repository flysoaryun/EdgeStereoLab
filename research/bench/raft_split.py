"""Export static NPU convolution blocks; stereo correlation and lookup stay on CPU."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import onnx
from onnxsim import simplify
from rknn.api import RKNN

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "sources/RAFT-Stereo"),
    str(ROOT / "sources/RAFT-Stereo/core"),
]
from raft_stereo import RAFTStereo


class Encoder(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, l, r):
        net = self.net
        # Avoid batch=2 splitting on this runtime. Use shared weights on each side.
        left = 2 * (l / 255.0) - 1
        right = 2 * (r / 255.0) - 1
        # cnet normally slices the context paths to the left batch half.
        # With dual_inp=False it returns the context tensors for the single image.
        *contexts, x = net.cnet(torch.cat([left, right]), dual_inp=True, num_layers=2)
        a = net.conv2(x[:1])
        b = net.conv2(x[1:])
        n = [v[0].tanh() for v in contexts]
        z = [block(v[1].relu()) for block, v in zip(net.context_zqr_convs, contexts)]
        return a, b, *n, *z


class Update(torch.nn.Module):
    def __init__(self, net, last):
        super().__init__()
        self.net = net
        self.last = last

    def forward(self, n0, n1, z0, z1, corr, flow):
        inp = [z0.chunk(3, dim=1), z1.chunk(3, dim=1)]
        update = self.net.update_block
        n = update([n0, n1], inp, iter32=False, iter16=True, iter08=False, update=False)
        n, mask, delta = update(n, inp, corr, flow, iter32=False, iter16=True)
        if self.last:
            return mask, delta[:, :1]
        return n[0], n[1], delta[:, :1]


def export(module, inputs, names, outputs, dst):
    torch.onnx.export(
        module,
        inputs,
        str(dst),
        input_names=names,
        output_names=outputs,
        opset_version=13,
        dynamo=False,
    )
    g, ok = simplify(str(dst))
    assert ok
    onnx.save(g, str(dst))
    rk = RKNN()
    try:
        assert rk.config(target_platform="rk3588") == 0
        assert rk.load_onnx(model=str(dst)) == 0
        assert rk.build(do_quantization=False) == 0
        assert rk.export_rknn(str(dst.with_suffix(".rknn"))) == 0
    finally:
        rk.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("w", type=int)
    p.add_argument("h", type=int)
    a = p.parse_args()
    cfg = SimpleNamespace(
        hidden_dims=[128] * 3,
        shared_backbone=True,
        mixed_precision=False,
        n_downsample=3,
        n_gru_layers=2,
        slow_fast_gru=True,
        corr_implementation="reg",
        corr_levels=4,
        corr_radius=4,
        context_norm="batch",
    )
    net = RAFTStereo(cfg).eval()
    net.load_state_dict(
        {
            k.removeprefix("module."): v
            for k, v in torch.load(
                ROOT / "weights/raftstereo-realtime.pth", map_location="cpu"
            ).items()
        }
    )
    prefix = f"raft_split_{a.w}x{a.h}"

    def path(stage):
        return ROOT / "models" / f"{prefix}_{stage}.onnx"

    pair = tuple(torch.rand(1, 3, a.h, a.w) * 255 for _ in range(2))
    enc = Encoder(net).eval()
    with torch.no_grad():
        feat_a, feat_b, n0, n1, z0, z1 = enc(*pair)
    export(
        enc,
        pair,
        ["left", "right"],
        ["feat_l", "feat_r", "n0", "n1", "z0", "z1"],
        path("enc"),
    )
    _, _, h, w = n0.shape
    features = (n0, n1, z0, z1, torch.rand(1, 36, h, w), torch.rand(1, 2, h, w))
    for last in [False, True]:
        export(
            Update(net, last).eval(),
            features,
            ["n0", "n1", "z0", "z1", "corr", "flow"],
            ["mask", "dx"] if last else ["newn0", "newn1", "dx"],
            path("last" if last else "step"),
        )
