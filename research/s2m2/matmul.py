"""Express the seven static ONNX contractions with rank-explicit matrix products for RKNN."""

from pathlib import Path
import onnx
from onnx import helper as H, TensorProto

D = Path(__file__).resolve().parents[1] / "models"
net = onnx.load(str(D / "s2m2_s_544x256.onnx"))
nodes = []
for n in net.graph.node:
    if n.op_type != "Einsum":
        nodes.append(n)
        continue
    eq = n.attribute[0].s.decode().replace(" ", "")
    a, b = n.input
    out = n.output[0]

    def push(op, ins, suffix, **attr):
        name = out + "_" + suffix
        nodes.append(H.make_node(op, ins, [name], name=name, **attr))
        return name

    if eq.endswith("->...nic"):
        a = push("Transpose", [a], "rows", perm=[2, 0, 1, 3])
        axes = out + "_axes"
        net.graph.initializer.append(H.make_tensor(axes, TensorProto.INT64, [1], [1]))
        b = push("Unsqueeze", [b, axes], "expand")
        c = push("MatMul", [a, b], "bmm")
        nodes.append(H.make_node("Transpose", [c], [out], perm=[1, 2, 0, 3], name=out))
    else:
        if eq in ["...ic,...jc->...ij", "...hic,...hjc->...hij"]:
            b = push("Transpose", [b], "keyT", perm=[0, 1, 3, 2])
        else:
            assert eq == "...ij,...jc->...ic"
        nodes.append(H.make_node("MatMul", [a, b], [out], name=out))
del net.graph.node[:]
net.graph.node.extend(nodes)
p = D / "s2m2_s_544x256_mm.onnx"
onnx.checker.check_model(net)
onnx.save(net, str(p))
