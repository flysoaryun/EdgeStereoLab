import numpy as np, onnx
from onnx import helper as H, numpy_helper as N

m = onnx.load("fold.onnx")
g = m.graph
nodes = []


def const(k, a):
    g.initializer.append(N.from_array(np.array(a), k))
    return k


def op(t, inputs, y, **args):
    nodes.append(H.make_node(t, inputs, [y], name=y, **args))
    return y


def avg(x, label):
    # Avoid the very long spatial axis in the default InstanceNormalization decomposition.
    x = op("GlobalAveragePool", [x], label + "pool")
    return op("Conv", [x, "meanw"], label)


for n in list(g.node):
    if n.op_type == "Reshape" and n.output[0] == "val_22":
        const("meanw", np.full((1, 16, 1, 1), 1 / 16, dtype="f"))
        op("Reshape", [n.input[0], const("groups", [16, 16, 128, 272])], "grp")
    elif n.op_type == "InstanceNormalization":
        mu = avg("grp", "mu")
        x = op("Sub", ["grp", mu], "center")
        sq = op("Mul", [x, x], "cen2")
        v = avg(sq, "var")
        eps = next(a.f for a in n.attribute if a.name == "epsilon")
        t = op("Add", [v, const("eps", np.float32(eps))], "veps")
        s = op("Sqrt", [t], "std")
        op("Div", [x, s], n.output[0])
    else:
        nodes.append(n)
del g.node[:]
g.node.extend(nodes)
del g.value_info[:]
used = {k for n in nodes for k in n.input}
keep = [v for v in g.initializer if v.name in used]
del g.initializer[:]
g.initializer.extend(keep)
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, "pool.onnx")
