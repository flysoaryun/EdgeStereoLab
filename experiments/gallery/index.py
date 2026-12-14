"""Build the visual comparison directly from the independent historical runs."""

from pathlib import Path
import json
import cv2 as cv

HERE = Path(__file__).resolve().parent
data = HERE.parent / "records"
scores = json.loads((data / "screen.json").read_text())["scores"]
names = {
    "las2l": "LAS2-L",
    "las2m": "LAS2-M",
    "ms": "MSNet2D",
    "lm": "LightStereo-M",
    "sa": "StereoAnything-LightStereo-S",
    "s2": "S²M²-S · 3 iterations",
    "raft": "RAFT-Stereo · 7 iterations",
}
names.update(
    {
        "cir" + str(i): "CIRNet · " + str(i) + (" update" if i == 1 else " updates")
        for i in [0, 1, 2, 4]
    }
)
aliases = {
    "lasL": "LAS2-L",
    "las": "LAS2-M",
    "s2": "S²M²-S · 1 iteration",
    "mixed": "CIRNet · 4 updates · mixed INT8",
    "fast": "CIRNet · 4 updates · fast FP16",
}


def name(k):
    if k in aliases:
        return aliases[k]
    return names[k.split("_")[1]]


scores["fast"] = json.loads((data / "cir_fast.json").read_text())["measured_fast_600"]
scores["mixed"] = json.loads((data / "cir_pipeline.json").read_text())[
    "timed_qqqf_424_7_0_300"
]
text = [
    """# 三个实拍场景的深度对比

每行从左到右依次为 **椅轮、桌下、强光标定板**。下方 38 组配置全部使用这三个场景。所有图共用 0.12–6 米对数色标，黄色近、紫黑色远，蓝灰色为无效点。点击预览可看原尺寸。三个场景没有稠密真值。

[校正后的左右图](../../samples) · [实验口径](../README.md) · [板端与 GPU 筛选结果](../data/screen_detail.csv) · [深度数组](depth)

| 椅轮 | 桌下 | 强光标定板 |
| --- | --- | --- |
| ![wheel](../../samples/wheel/left.png) | ![desk](../../samples/desk/left.png) | ![glare](../../samples/glare/left.png) |

输入图包含左侧匹配余量。预览只展示目标区域。各行标注对应轮次测到的处理频率，包含整次回放的其他场景。详细时延、准确度和迭代次数以实验表为准。fast 和 mixed 为后续优化，其他 36 行来自早期筛选。

[点云导出工具](view.py)支持将任一配置、任一场景转换为 PLY。请在仓库根目录运行以下示例。

```sh
python experiments/gallery/view.py --cloud gpu_raft_424 --scene wheel --out raft.ply
python experiments/gallery/view.py --cloud gpu_las2l_424 --scene wheel --out las.ply
python experiments/gallery/view.py --cloud fast --scene desk --out cirnet.ply
```

文件名是命令中 --cloud 的参数。--scene 支持 wheel、desk、glare。depth 目录内每张 PNG 都是三幅横向拼接的 16 位轴向深度，单位毫米。0 表示无效或超出 65.535 米存储范围。点云使用实验的 87° × 58° 虚拟视场，右、下、前分别为 X、Y、Z 正方向，默认忽略 6 米以外的点。毫米取整只用于归档预览和点云，原始指标用浮点结果计算。
"""
]
for device in ["RK3588S", "RTX 5090 Laptop"]:
    for width in [424, 640]:
        text.append(f"## {device} · {width} × {240 if width == 424 else 352}\n")
        for k, v in sorted(scores.items(), key=lambda item: -item[1]["hz"]):
            if k.startswith("gpu_") != (device != "RK3588S"):
                continue
            a = cv.imread(str(HERE / "depth" / f"{k}.png"), cv.IMREAD_UNCHANGED)
            if a.shape[1] != 3 * width:
                continue
            text.append(
                f"**{name(k)}** · {v['hz']:.2f} Hz · [`{k}`](depth/{k}.png)\n\n![{k}](preview/{k}.png)\n"
            )
(HERE / "README.md").write_text("\n".join(text))
