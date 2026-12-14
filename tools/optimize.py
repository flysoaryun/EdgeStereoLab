"""Specialize CIRNet to a 544 x 256 FP16 graph and external ARM kernels."""

import onnx, numpy as np, copy
from pathlib import Path
from onnx import numpy_helper as nh, helper as oh
from onnx.utils import Extractor


def alter(src, dst, trim=False, gates=False, norm=False, deconv=False):
    m = onnx.load("build/split544/" + src + ".onnx")
    g = m.graph
    weights = {w.name: nh.to_array(w) for w in g.initializer}
    out = []

    def const(name, x):
        g.initializer.append(nh.from_array(np.array(x), name))
        return name

    def op(ty, ins, n, **kw):
        name = n if isinstance(n, str) else n[0]
        out.append(
            oh.make_node(
                ty, ins, [n] if isinstance(n, str) else n, name="fp/" + name, **kw
            )
        )
        return n

    if gates:
        z, r = [next(n for n in g.node if "/conv" + k + "/" in n.name) for k in "zr"]
        assert z.input[0] == r.input[0]
        sig = [n.output[0] for n in g.node if n.op_type == "Sigmoid"]
    for n in g.node:
        if gates:
            if n.op_type == "Slice" and n.output[0] in (
                "/Slice_output_0",
                "/Slice_1_output_0",
            ):
                continue
            if n.name == z.name:
                u = copy.deepcopy(n)
                u.name = "fp/zr"
                u.output[0] = "zr"
                for j in [1, 2]:
                    u.input[j] = const(
                        "zr_" + str(j),
                        np.concatenate([weights[z.input[j]], weights[r.input[j]]]),
                    )
                out.append(u)
                c = op(
                    "Slice",
                    [
                        "ctx",
                        const("start", [0]),
                        const("stop", [128]),
                        const("ax", [1]),
                    ],
                    "ctx_zr",
                )
                op("Add", ["zr", c], "zrctx")
                op("Sigmoid", ["zrctx"], "zrval")
                op("Split", ["zrval"], sig, axis=1)
                continue
            if (
                n.name == r.name
                or n.op_type == "Sigmoid"
                or (n.op_type == "Add" and n.input[0] in [z.output[0], r.output[0]])
            ):
                continue
        if norm and n.op_type == "InstanceNormalization":
            pars = {
                x.output[0]: nh.to_array(x.attribute[0].t)
                for x in g.node
                if x.op_type == "Constant"
            }
            assert (pars[n.input[1]] == 1).all() and (pars[n.input[2]] == 0).all()

            def mean(x, k):
                a = op(
                    "AveragePool", [x], k + "tile", kernel_shape=[8, 8], strides=[8, 8]
                )
                return op("AveragePool", [a], k, kernel_shape=[8, 17], strides=[8, 17])

            x = n.input[0]
            v = op("Sub", [x, mean(x, "avg")], "centered")
            s = mean(op("Mul", [v, v], "sq"), "variance")
            e = op("Add", [s, const("eps", np.float32(n.attribute[0].f))], "ve")
            op("Div", [v, op("Sqrt", [e], "stdv")], n.output[0])
            continue
        if (
            deconv
            and n.op_type == "ConvTranspose"
            and n.input[1] == "m.spx_gru.0.weight"
        ):
            w, b = [weights[x] for x in n.input[1:]]
            assert w.shape == (64, 9, 4, 4)
            a = np.zeros((2, 2, 9, 64, 3, 3), np.float32)
            for y in range(4):
                for x in range(4):
                    i = (y - 1) % 2
                    j = (x - 1) % 2
                    a[i, j, :, :, 1 + (i + 1 - y) // 2, 1 + (j + 1 - x) // 2] = w[
                        :, :, y, x
                    ].T
            op(
                "Conv",
                [
                    n.input[0],
                    const("subpix", a.reshape(36, 64, 3, 3)),
                    const("bias", np.tile(b, 4)),
                ],
                "preShuffle",
                kernel_shape=[3, 3],
                pads=[1] * 4,
            )
            op("DepthToSpace", ["preShuffle"], n.output[0], blocksize=2, mode="DCR")
            continue
        out.append(n)
    del g.node[:]
    g.node.extend(out)
    ins = [i.name for i in g.input]
    outs = [v.name for v in g.output if not (trim and v.name.startswith("mask"))]
    m = Extractor(m).extract_model(ins, outs)
    onnx.checker.check_model(m)
    onnx.save(m, "build/opt/" + dst + ".onnx")
    print(src, dst, len(m.graph.node), flush=True)


Path("build/opt").mkdir(parents=True, exist_ok=True)
alter("enc", "norm", norm=True)


alter("first", "first", trim=True, gates=True)
alter("fine", "loop", trim=True, gates=True)
alter("fine", "fine", gates=True)
alter("end", "shuffle", deconv=True)
for src, dst in [("first", "wide")]:
    m = onnx.load("build/opt/" + src + ".onnx")
    g = m.graph
    n = next(n for n in g.node if n.op_type == "Resize")
    a = next(x for x in g.input if x.name == "coarse")
    a.type.tensor_type.shape.dim[2].dim_value = 64
    a.type.tensor_type.shape.dim[3].dim_value = 136
    for u in g.node:
        for j, v in enumerate(u.input):
            if v == n.output[0]:
                u.input[j] = "coarse"
    g.node.remove(n)
    m = Extractor(m).extract_model(
        [v.name for v in g.input], [v.name for v in g.output]
    )
    onnx.checker.check_model(m)
    onnx.save(m, "build/opt/" + dst + ".onnx")

# Expose low-resolution descriptors and split off the geometry engine.
m = onnx.load("build/opt/norm.onnx")
names = {
    "/Slice_2_output_0": "lo",
    "/Slice_3_output_0": "ro",
    "/Concat_4_output_0": "cost",
}
for j in [0, 2, 4]:
    n = next(
        n
        for n in m.graph.node
        if n.name == f"/geometry_aggregation/att{j}/im_att/im_att.1/Conv"
    )
    names[n.output[0]] = "att" + str(j)
for n in m.graph.node:
    for lst in (n.input, n.output):
        for i, x in enumerate(lst):
            lst[i] = names.get(x, x)
for a in m.graph.value_info:
    a.name = names.get(a.name, a.name)
m = onnx.shape_inference.infer_shapes(m)


def cut(m, ins, outs, name):
    z = Extractor(m).extract_model(ins, outs)
    onnx.checker.check_model(z)
    onnx.save(z, "build/opt/" + name + ".onnx")
    print(
        name,
        [
            (a.name, [q.dim_value for q in a.type.tensor_type.shape.dim])
            for a in [*z.graph.input, *z.graph.output]
        ],
    )


att = ["att0", "att2", "att4"]
cut(
    m,
    ["left", "right"],
    ["xl", "xr", "lo", "ro", "a", "coarse", "stem"] + att,
    "feature",
)
cut(m, ["cost"] + att, ["geo", "d0"], "geometry")
m = onnx.load("build/opt/shuffle.onnx")
for w in m.graph.initializer:
    if w.name in ("subpix", "bias"):
        a = nh.to_array(w)
        v = a.reshape((4, 9) + a.shape[1:]).swapaxes(0, 1).copy().reshape(a.shape)
        w.CopyFrom(nh.from_array(v, w.name))
cut(onnx.shape_inference.infer_shapes(m), ["stem", "mask"], ["preShuffle"], "logits")
