import numpy as np, onnx, sys, cv2 as cv
from onnx import helper as H, numpy_helper as N
from pathlib import Path

D = Path.cwd()
m = onnx.load(D / "part00.onnx")
g = m.graph
inits = {x.name: x for x in g.initializer}
old = list(g.node)
new = []
i = 0
while i < len(old):
    n = old[i]
    if n.op_type == "Conv" and i + 6 < len(old) and old[i + 2].op_type == "Erf":
        assert old[i + 6].op_type == "Conv"
        for v, k in [
            (n.input[1], 1.702),
            (n.input[2], 1.702),
            (old[i + 6].input[1], 1 / 1.702),
        ]:
            t = inits[v]
            t.CopyFrom(N.from_array(N.to_array(t) * k, v))
        a = n.output[0]
        new.extend(
            [
                n,
                H.make_node("Sigmoid", [a], [a + "_sig"], name=a + "_sig"),
                H.make_node(
                    "Mul", [a, a + "_sig"], [old[i + 5].output[0]], name=a + "_mul"
                ),
            ]
        )
        i += 6
    else:
        new.append(n)
        i += 1
del g.node[:]
g.node.extend(new)
del g.value_info[:]
used = {k for n in new for k in n.input}
keep = [v for k, v in inits.items() if k in used]
del g.initializer[:]
g.initializer.extend(keep)
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, "fold.onnx")
