"""Build the fast and strict FP16 subgraphs from the repository root."""

from pathlib import Path
from rknn.api import RKNN


def check(result, stage):
    if result != 0:
        raise RuntimeError(f"{stage} failed with RKNN status {result}")


def build(p, level):
    print(f"Building {p} at level {level}", flush=True)
    r = RKNN()
    try:
        check(
            r.config(
                target_platform="rk3588",
                optimization_level=level,
                float_dtype="float16",
            ),
            "config",
        )
        check(r.load_onnx(model=str(p)), "load")
        check(r.build(do_quantization=False), "compile")
        check(r.export_rknn(str(p.with_suffix(".rknn"))), "export")
    finally:
        r.release()


if __name__ == "__main__":
    for stage in ("enc", "end"):
        build(Path("build/split544") / (stage + ".onnx"), 2)
    for stage in ("feature", "geometry", "wide", "loop", "fine", "logits", "first"):
        build(Path("build/opt") / (stage + ".onnx"), 3)
