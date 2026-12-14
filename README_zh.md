![EdgeStereoLab · RK3588S 双目深度。CIRNet FP16 在 424 × 240 下实测 10.85 Hz。右图来自实拍椅轮的深度点云。](docs/overview.png)

<p align="center">
  <a href="README.md"><b>English</b></a> &nbsp; · &nbsp;
  <a href="docs/setup.md"><b>编译与部署</b></a> &nbsp; · &nbsp;
  <a href="experiments/gallery/README.md"><b>深度图与点云</b></a> &nbsp; · &nbsp;
  <a href="experiments/models.md"><b>模型清单</b></a> &nbsp; · &nbsp;
  <a href="experiments/README.md"><b>全部实验</b></a>
</p>

**EdgeStereoLab** 研究机器人双目深度估计，提供可在 RK3588S 上运行的 [CIRNet](https://github.com/haopengwang073/CIRNet) 推理代码。三核 NPU 和 ARM NEON 共同处理一对图像，保留 **424 × 240 输出和四次细化**。

加速 FP16 版连续回放 **600 帧，实测 10.85 Hz**，每帧都在 100 ms 内完成。用仓库代码重新编译后复测 **10.78 Hz**，同样没有超时帧。

## 超过 10 Hz，深度图表现如何？

![校正左图、加速 FP16 和混合 INT8 同帧对比。从左到右为椅轮、桌下、强光标定板。](docs/cirnet.png)

可以先看椅座后方的小轮、桌下细杆和标定板上沿的圆孔。三组场景共用同一个对数色标，**浅色近，深色远，蓝灰色代表无效点**。左图只展示与深度图对齐的 424 列。实际输入在左侧多保留了 96 列真实画面，供近距离匹配使用。

[椅轮左右目](samples/wheel) · [桌下左右目](samples/desk) · [强光标定板左右目](samples/glare) · [38 组原尺寸结果与点云](experiments/gallery/README.md)

### 连续 600 帧的耗时

![RK3588S 单帧回放 600 帧。中位数 92.42 ms，P95 为 93.92 ms，最慢 95.77 ms。](docs/latency.svg)

| CIRNet 四次细化 | 帧数 | Hz ↑ | 中位耗时 | P95 | 最慢 | 超过 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 初版 FP16 | 60 | 3.42 | 292.05 ms | 294.60 ms | 295.83 ms | 60 |
| 严格 FP16 | 60 | 7.13 | 140.74 ms | 142.39 ms | 143.64 ms | 60 |
| 混合 INT8 | 300 | 10.59 | 94.39 ms | 96.40 ms | 97.73 ms | 0 |
| **加速 FP16 · 上图** | **600** | **10.85** | **92.42 ms** | **93.92 ms** | **95.77 ms** | **0** |
| 加速 FP16 · 重编译复测 | 600 | 10.78 | 93.04 ms | 94.75 ms | 96.94 ms | 0 |

预热后，从内存循环读取六对 1920 × 1080 灰度图。计时包括双目校正、补边、推理、有效性检查和深度换算，未计入相机采集、传输、文件读写和显示。600 帧用来检查这六组场景的重复运行耗时。

[逐帧记录](benchmarks/latency.csv) · [各阶段耗时](experiments/data/cir_fast.csv) · [多帧并行吞吐与单帧延迟](experiments/data/cir_pipeline.csv)

## RK3588S 超过 10 Hz 的实测对比 · 最终方案与五组基线

前两行都是 CIRNet，输出均为 424 × 240。**第一行是最终采用的四次细化版（Fast FP16，10.85 Hz）**，第二行跳过细化，达到 **16.06 Hz**。可以重点对比前景椅轮和桌下细腿的轮廓。

![同一组三个场景。首行为四次细化的 CIRNet 10.85 Hz，后面依次为零次细化的 CIRNet、LightStereo-S、LAS2-L、LightStereo-M 和 LAS2-M。](docs/over10.png)

第 2–6 行是早期筛选中超过 10 Hz 的五组配置，按频率从高到低排列。其中 **LAS2-M** 在 Cones 和 Teddy 两张真值图上的平均视差误差最低，输出 640 × 352，实测 11.01 Hz。图中缩小了 LAS2-M 的展示尺寸，[画廊](experiments/gallery/README.md)保留了原始分辨率。

### 速度和精度怎么选？

![RK3588S 上的 17 组配置。高亮行为四次细化的 CIRNet Fast FP16，输出 424 × 240，实测 10.85 Hz，EPE 为 0.3030 px。](experiments/figures/screening.svg)

保留四次细化和 424 × 240 输出，**CIRNet 从 3.42 Hz 提升至 10.85 Hz，达到初版的 3.17 倍**。在同样的 Cones 和 Teddy 裁剪图上，平均绝对视差误差（EPE）从 **0.3034 px 变为 0.3030 px**，基本持平。在超过 10 Hz 的七组配置中，Fast FP16 在这两张图上的 EPE 最低。

虚线标出六场景板端回放的 10 Hz 门槛，右侧深灰条越短，误差越小。上面的三个实拍场景没有稠密真值。

[三组 CIRNet 优化结果](benchmarks/cirnet_screening.csv) · [36 组板端与 GPU 测试](benchmarks/screening.csv) · [边缘、下沿和近场指标](experiments/data/screen_detail.csv) · [LAS2、RAFT-Stereo 与 S²M² 实验](experiments/README.md)

## 混合 INT8 保住了一个容易漏掉的圆孔

![局部放大。A 在孔内，B 在板面。快速 FP16 几乎将两处预测为同一距离，混合 INT8、高分辨率 CIRNet、RAFT 和 S²M² 都保留了深度变化。](docs/opening.png)

**A 是透过圆孔看到的背景，B 是紧邻下方的板面。** 快速 FP16 预测两处只相差 **1.3 cm**，所以圆孔看起来像被填平了。混合 INT8 预测两者相差 **36.4 cm**，圆孔轮廓很明显。两个测量框内的像素都有有效预测。

原始 FP16 在 424 × 240 时也把孔抹平了。同样四次细化，原版 CIRNet 提高到 640 × 352 后，两处预测相差 **45.9 cm**，板端速度降到 **1.71 Hz**。RAFT-Stereo 和 S²M²-S 也预测孔后更远。孔边同时包含前景和背景，匹配时容易混在一起。分辨率与量化方式都会影响这处细节。这个场景没有独立测距真值，无法确定哪一个距离最准。

[各模型局部深度](experiments/opening.csv) · [选区和计算方法](benchmarks/README.md#opening-in-the-calibration-board)

## 为什么默认用快速 FP16？

扩大测试范围后，快速 FP16 与原版的差异更小。在 **Midd1** 场景，混合 INT8 的视差误差从 **0.521 px 上升到 3.497 px**，快速 FP16 为 **0.522 px**。

| CIRNet 版本 | EPE ↓ | Bad2 ↓ | 边缘 Bad2 ↓ | A1 变化超过 10% ↓ | D435i 差值中位数 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 FP16 | 0.8864 px | 3.94% | 18.32% | 基准 | 0.320 cm |
| **快速 FP16** | **0.8874 px** | **3.95%** | **18.38%** | **0.0063%** | **0.320 cm** |
| 混合 INT8 | 1.1377 px | 6.50% | 19.72% | 19.41% | 0.781 cm |

这轮评测使用独立的 **103 对图像**，与早期筛选的两张裁剪图分开统计。只有 Middlebury 提供了视差真值。

- **21 对 Middlebury** 统计平均绝对视差误差、误差超过 2 px 的像素占比，以及边缘区域的同一指标。
- **27 对 Cerberus A1** 在共同有效区域内，统计预测深度相对原 FP16 变化超过 10% 的像素比例。
- **55 对 RealSense D435i** 在相机参考深度 0.2–3 米内，统计预测与参考的绝对差中位数。

[103 对逐帧数据](experiments/data/cir_103.csv) · [快速 FP16 逐场景误差](benchmarks/middlebury.csv) · [评测方法](benchmarks/README.md)

## 运行样例

**电脑上看点云**只需要 NumPy 和 OpenCV。在仓库根目录执行下面的命令，即可从已有深度数据导出封面中的椅轮点云。

```sh
python experiments/gallery/view.py --cloud fast --scene wheel --out chair.ply
```

**在 RK3588S 上推理**，先按[部署指南](docs/setup.md)获取模型、编译 RKNN 子图和板端运行库，再执行以下命令。

```sh
taskset -c 4-7 python3 runtime/stereo.py samples/wheel/left.png samples/wheel/right.png \
    --fb 17.952662056042673 --frames 60
```

输出为 `output/depth.npy`（米）和 `output/preview.png`。样例图已校正，运行时省去了曲线中包含的鱼眼映射步骤。换相机时，将 `--fb` 改为校正后水平焦距（像素）乘以基线（米），或用 `--maps` 传入原始图像对应的校正映射。

<details>
<summary><b>单帧中位耗时如何从 292 ms 降到 92 ms</b></summary>

CIRNet 拆成多个 RKNN 子图后，兼容张量共享缓冲区，CPU 用 NEON 做局部相关性查询。strict 保留原 RKNN 编码器和输出头，fast 还把初始匹配代价构建和末端加权上采样移到 CPU。两者都使用 FP16 NPU 张量，CPU 有浮点累加。fast 用向量近似求指数，个别像素的预测会发生变化。

重编译后，两个模式各自对照其原始版本，六组输入的深度值与无效掩码均逐像素一致。strict 复测为 7.08 Hz，fast 为 10.78 Hz。

[原生算子](runtime/native) · [ONNX 导出和图优化](tools) · [运行接口](runtime/stereo.py)

</details>

仓库提供 CIRNet fast 和 strict 两条 FP16 部署路径。其余模型和混合 INT8 保留实验结果。权重、SDK 和外部数据集从各自上游获取。

[标定、视场和下沿](experiments/geometry.md) · [研究脚本](research/README.md) · [权重校验值](experiments/checkpoints.csv) · [首页图表生成代码](experiments/readme_figures.py)
