"""Count dense convolution and matrix-product operations in the actual inference path.

PyTorch counts one multiplication plus one addition as two operations. Elementwise
ops, pooling, reductions, sampling, memory traffic and the CUDA sampler are excluded.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode
from compare import load, prepare

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", choices=["las2s", "las2m", "las2l", "raft_cuda"])
name = parser.parse_args().model
run = load(name)
rows = []
for w, h in [(848, 480), (448, 256), (320, 192), (224, 128)]:
    inputs, _ = prepare("cones", w, h)
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.float16, enabled=name != "raft_cuda"),
    ):
        with FlopCounterMode(display=False) as counts:
            run(*inputs)
    by_operator = {
        str(op): int(n) for op, n in counts.get_flop_counts()["Global"].items()
    }
    ops = sum(by_operator.values())
    row = dict(
        model=name,
        content_wh=[w, h],
        tensor_hw=list(inputs[0].shape[-2:]),
        by_operator=by_operator,
        gops=ops / 1e9,
        ideal_int8_ms_at_6tops=ops / 6e9,
        peak_fraction_for_12_84ms=ops / (6e9 * 12.84),
    )
    rows.append(row)
    print(row, flush=True)
(Path(__file__).resolve().parents[1] / "results" / f"ops_{name}.json").write_text(
    json.dumps(rows, indent=2)
)
