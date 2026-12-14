from pathlib import Path
import json, onnx
from onnx import helper as H

D = Path.cwd()
model = onnx.load(str(D / "s2m2_s_544x256_mm.onnx"))
model = onnx.shape_inference.infer_shapes(model)
g = model.graph
values = {v.name: v for v in [*g.input, *g.value_info, *g.output]}
constants = {v.name: v for v in g.initializer}
need = {"disp"}
nodes = []
for i in reversed(range(len(g.node))):
    n = g.node[i]
    if set(n.output) & need:
        nodes.append((i, n))
        need.update(n.input)
nodes.reverse()
cuts = [
    0,
    36,
    349,
    608,
    916,
    1190,
    1520,
    1645,
    1893,
    1929,
    1985,
    2307,
    2359,
    2671,
    2721,
    3030,
    len(g.node),
]
parts = []
groups = [[(i, n) for i, n in nodes if lo <= i < hi] for lo, hi in zip(cuts, cuts[1:])]
future = {"disp"}
for idx in reversed(range(len(groups))):
    grp = [n for i, n in groups[idx]]
    outs = [o for n in grp for o in n.output]
    consumed = {i for n in grp for i in n.input if i}
    inp = sorted(consumed - set(outs) - constants.keys())
    out = [a for a in outs if a in future]
    future.update(inp)
    p = D / f"part{idx:02}"
    part = H.make_graph(
        grp,
        p.stem,
        [values[k] for k in inp],
        [values[k] for k in out],
        [v for k, v in constants.items() if k in consumed],
        value_info=[values[k] for k in outs if k in values and k not in out],
    )
    m = H.make_model(part, opset_imports=model.opset_import)
    m.ir_version = model.ir_version
    onnx.save(m, str(p.with_suffix(".onnx")))
    item = dict(name=p.name, inputs=inp, outputs=out)
    parts.append(item)
    print(
        idx,
        len(grp),
        len(inp),
        len(out),
        [v.type.tensor_type.elem_type for v in part.input],
        flush=True,
    )
(D / "parts.json").write_text(json.dumps(parts[::-1]))
