from pathlib import Path
import onnx, sys, numpy as np
from onnx import helper as H, numpy_helper as N

D = Path.cwd()
idx = int(sys.argv[1])
m = onnx.load(D / f"part{idx:02}.onnx")
g = m.graph


def prune(outputs):
    ns = []
    need = set(outputs)
    for n in reversed(g.node):
        if any(k in need for k in n.output):
            need.update(n.input)
            ns.append(n)
    del g.node[:]
    g.node.extend(ns[::-1])
    for field in [g.input, g.initializer, g.output]:
        keep = [
            v for v in field if v.name in (set(outputs) if field is g.output else need)
        ]
        del field[:]
        field.extend(keep)


if idx == 10:
    prune(["add_153", "clamp_23"])
if idx == 8:
    prune(["conv2d_129", "tanh_2"])
nodes = []
i = 0
g.initializer.append(N.from_array(np.array(1.702, "f"), "gelu_scale"))
while i < len(g.node):
    n = g.node[i]
    if n.op_type == "Div" and g.node[i + 1].op_type == "Erf":
        out = g.node[i + 4].output[0]
        x = n.input[0]
        assert x in g.node[i + 4].input
        nodes.extend(
            [
                H.make_node("Mul", [x, "gelu_scale"], [out + "_x"], name=out + "_x"),
                H.make_node("Sigmoid", [out + "_x"], [out + "_s"], name=out + "_s"),
                H.make_node("Mul", [x, out + "_s"], [out], name=out),
            ]
        )
        i += 5
    else:
        nodes.append(n)
        i += 1
del g.node[:]
g.node.extend(nodes)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
g = m.graph
print([v.name for v in g.input], [v.name for v in g.output])
onnx.save(m, f"fast{idx}.onnx")
