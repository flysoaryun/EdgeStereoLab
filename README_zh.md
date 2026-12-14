# EdgeStereoLab

[English](README.md) · [编译与运行](docs/setup.md) · [36 组早期筛选数据](benchmarks/screening.csv)

[**网络与权重清单**](experiments/models.md) · [**全部实验索引**](experiments/README.md) · [**38 组深度图和点云**](experiments/gallery/README.md) · [历史实验脚本](research/README.md)

查模型速度和精度时，先看[测试口径](experiments/README.md)。相机与几何问题单列在[标定、扩列和下沿实验](experiments/geometry.md)。

在 RK3588S 上部署双目深度估计。仓库提供 CIRNet 四次迭代的 FP16 推理代码、三组实拍双目样例，以及 LAS2、S²M²、RAFT-Stereo、LightStereo 等模型的对比结果。

**公开版重新编译后，424 × 240 单帧串行推理实测 10.78 Hz**。三核 NPU 共同处理一对图像，连续回放 600 帧，P50 为 93.04 ms，P95 为 94.75 ms，最长 96.94 ms。测试包含校正、补边、网络推理和深度换算，未计入相机采集、发布和显示。

| 校正左图，点击查看左右目 | Fast FP16 深度预测 |
| --- | --- |
| [![椅轮](samples/wheel/left.png)](samples/wheel) | ![椅轮深度](samples/wheel/depth.png) |
| [![桌下](samples/desk/left.png)](samples/desk) | ![桌下深度](samples/desk/depth.png) |
| [![强光标定板](samples/glare/left.png)](samples/glare) | ![标定板深度](samples/glare/depth.png) |

两张输入各为 520 × 240，左侧多留 96 列真实图像用于近距离匹配。输出对应左图最右侧的 424 列。三张深度图共用 0.12 至 6 米的对数色标，浅色近、深色远、蓝灰色无效。三组实拍均无测距真值。

## 使用样例

按[部署步骤](docs/setup.md)生成模型、编译运行库并设置环境后，在板端仓库根目录执行以下命令。将两处 `wheel` 换成 `desk` 或 `glare` 可运行其他样例。

```sh
taskset -c 4-7 python3 runtime/stereo.py samples/wheel/left.png samples/wheel/right.png \
    --fb 17.952662056042673 --frames 60
```

结果保存在 `output/depth.npy` 和 `output/preview.png`。深度单位为米，无效点为 NaN。示例的 `--fb` 仅适用于这三组图。换相机时要用校正后水平焦距（像素）乘以双目基线（米）。

## 优化效果

最初四次迭代的板端中位耗时约 292 ms。分段执行后，RKNN 子图共享兼容张量，CPU 用 NEON 做局部相关性查询。strict 保留原编码器和输出头，fast 还将初始代价体计算及末端加权上采样移到 CPU。两者都用 FP16 NPU 张量，CPU 部分有浮点累加，fast 使用向量化指数近似。

![首次 600 帧实测](docs/latency.svg)

首次回放 fast 为 10.85 Hz，strict 为 7.13 Hz。[逐帧延迟](benchmarks/latency.csv)对应这次记录。按公开代码重新编译后，fast 为 10.78 Hz，strict 为 7.08 Hz。两种模式各自与原版对照，六组输入的深度值与无效掩码逐像素相同。样例已校正，直接运行样例会省去原始鱼眼图的校正时间。

## 为什么主推 FP16

| 版本 | Middlebury 平均误差 | 边缘 Bad2 | A1 相对原版深度变化超过 10% 的像素 |
| --- | ---: | ---: | ---: |
| 原 FP16 | 0.8864 px | 18.32% | 基准 |
| 加速 FP16 | 0.8874 px | 18.38% | 0.0063% |
| 混合 INT8 | 1.1377 px | 19.72% | 19.41% |

103 对输入包含 21 对 Middlebury、27 对 A1 和 55 对 D435i。只有 Middlebury 使用视差真值。例如 Midd1 场景，原 FP16、加速 FP16、混合 INT8 的平均视差误差分别为 0.521、0.522、3.497 px。[逐场景数据](benchmarks/middlebury.csv)和[统计口径](benchmarks/README.md)可用于核对。早期筛选只用了 Cones 和 Teddy 两张真值图，误差不能与本表直接横比。

仓库提供两条 FP16 推理路径。其余模型与混合 INT8 仅提供实验数据。上游代码、模型权重、SDK 和外部数据集需单独获取。
