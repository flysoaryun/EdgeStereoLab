# 双目深度实验档案

[网络和权重清单](models.md) · [38 组深度图与点云](gallery/README.md) · [标定与下沿](geometry.md) · [复现实验](../research/README.md) · [项目首页](../README_zh.md)

目标是保留至少 **424 × 240** 的有效输入，在 RK3588S 上每秒完成 10 对以上的双目匹配，并减少边缘误差和近距离截断。这里保留了低分辨率、错误转换和速度未达标的过程数据，方便追溯取舍。

| 想核对的结果 | 实验观察 | 数据 |
| --- | --- | --- |
| 当前单帧版本 | CIRNet 四次更新，FP16 公开版重编译复测 10.78 Hz，600 帧无一超过 100 ms | [验收与原始计时](../README.md) |
| 较高分辨率 | LAS2-M 640 × 352，混合量化、三核分条和底部上下文，同板复测 11.01 Hz | [分条试验](data/las_tiles.csv) · [同板复测](data/screen_detail.csv) |
| 较低误差 | 21 个 Middlebury 场景中 S²M²-S 三次细化平均 0.581 px，在主机 GPU 上评测 | [四模型质量对比](data/cir_103.csv) |
| 低延迟的代价 | 混合 INT8 达到 10.59 Hz，A1 共同有效区内 19.41% 的像素相对原 FP16 深度变化超过 10% | [汇总](../benchmarks/quality.csv) |
| 左下角无效、下沿变平 | 扩列增加右目匹配范围，原尺度下沿补算处理大视差，两者影响不同 | [几何实验](geometry.md) |

## 01 · 首轮 GPU 和 RKNN

[ViSiR-Parkour 的双目配置](models.md)引出了最初的主机实验。RTX 5090 Laptop 上对 LAS2-S/M/L/H、RAFT-Stereo 两种采样器和 Fast-FoundationStereo 测了三档尺寸。每组取 Cones 和 Teddy 的中央 448 × 256 裁剪，缩放至目标尺寸，必要时补到 32 的倍数。预测视差还原到原裁剪坐标。每场景预热 10 次、计时 30 次，统计有效真值。848 档放大的是同一裁剪，并未新增原始纹理。

- [21 组 GPU 前向](data/gpu.csv) · [计算量](records/operations.json) · [模拟器与 ONNX 逐场景偏差](data/simulation.csv)。计算量只含卷积与矩阵乘，一次乘加按两次运算估计。理想 TOPS 换算无法覆盖访存、相关性采样和其他 CPU 开销。
- [56 组 RKNN 记录](data/rknn.csv)区分单对、两对串行、两对并行。cores7 表示三核掩码。quick 是激活近似，mm 表示矩阵乘改写，int8 是量化版本。失败的 RAFT 整图转换虽然单次中位数只有 118.60 ms，但 Bad2 为 100%。[失败记录](records/invalid.json)保留排查。分段后 320 × 192 的误差降至 1.151 px，单次中位数为 154.02 ms。
- [GPU 明细](records/gpu.json) · [RKNN 明细](records/rknn.json) · [模拟明细](records/simulation.json)。模拟器用于验证数值，不能作板端计时。

## 02 · RealSense 与机器人

[主机两模型](data/ir_host.csv) · [125 组板端配置](data/ir_board.csv) · [9 组连续流](data/ir_stream.csv) · [64 组画质记录](data/ir_quality.csv) · [逐帧时间](records/ir_timing.json) · [质量原始统计](records/ir_quality.json)

早期回放含走廊和 10 对 D435i FOD 红外图。用后者在相机有效深度 0.2–2.0 m 范围比较，统一对齐到 848 × 480。边缘按相邻有效像素深度变化大于 5 cm 选取。相机深度会受投射器、遮挡和低纹理影响。camera_mae_cm 为与相机的平均绝对差。没有完全相同配置的画质记录时，板端表保留空白。

- 424 档单路三条带的混合量化 LAS2-M 和 L 分别为 26.84 和 17.89 Hz。RAFT-Stereo 分段同档为 3.35 Hz。图像已校正，未包含后来实测中的原始鱼眼预处理与左侧扩列。
- `parallel` 表示两路各占一核，`strip3` 是单路三条带，`strip_dual` 是双路依次分条。guided 采用引导上采样。连续流的 delivered、延迟和输出间隔需分开查看。
- [D435 设备测试](records/d435.json)包含相机原生深度和关闭投射器的实测。该次 USB 2.1 配置拿到一路红外和深度，未拿到同步左右红外。被动模式 848 × 480 的深度有效率约 22.21%，不把它算作网络对相机左右目的对照。
- [Cerberus A1 主机前向](records/a1.json)记录 LAS2-L 和 RAFT 的三档分辨率。独立的 [103 对评测](data/cir_103.csv)中使用 A1、D435i 和 Middlebury。抽帧与同步方法见[研究工具](../research/README.md)。

## 03 · 鱼眼与扩列

[完整说明](geometry.md) · [机载实时与回放](data/live.csv) · [纵向校正与 2×](data/vertical.csv) · [虚拟焦距](data/focal.csv) · [扩列](data/margin.csv) · [下沿速度](data/bottom.csv) · [下沿剖面](data/profile.csv) · [逐帧处理记录](records/live.json)

## 04 · 换模型与分块

![RK3588S 上 14 组早期配置与 3 组 CIRNet 优化结果](figures/screening.svg)

高亮行是四次细化的 CIRNet Fast FP16，输出 424 × 240。相同配置的初版（Original）为 3.42 Hz，加速后为 10.85 Hz。两张真值图上的 EPE 从 0.3034 px 变为 0.3030 px，边缘 Bad2 从 16.76% 变为 16.78%。

[三组 CIRNet 优化结果](../benchmarks/cirnet_screening.csv) · [36 组主机和板端筛选](../benchmarks/screening.csv) · [底部、有效率和三个实拍区域](data/screen_detail.csv) · [处理耗时明细](records/screen.json)

这一轮的真值区域改为 Cones 和 Teddy 的 448 × 208 中央裁剪，139,214 个有效点。边缘 Bad2 只看 5 × 5 邻域真值全部有效且极差超过 3 px 的点，误差大于 2 px 计错。下部 EPE 对 y ≥ 166 的有效点统计。前述 448 × 256 实验和后面的 21 场景实验使用不同评分区域。详见[评测说明](../benchmarks/README.md)。实拍桌下、椅轮和鞋尖误差的参照来自稀疏匹配。

- 表中 `las`、`lasL`、`s2` 依次是板端 LAS2-M、LAS2-L 和 S²M²-S。其余行由设备、模型和输出宽度组成。sa 是 StereoAnything-LightStereo-S，lm 是 LightStereo-M，ms 是 MSNet2D，cir 后的数字为更新次数。
- [27 组分条记录](data/las_tiles.csv)及[明细](records/tiling.json)。L424 是 424 × 240，L512 为 512 × 256，288、320、336 表示 512 宽下的高度。M600、M640 分别为 600 × 336 和 640 × 352。后缀数字表示多读的底部行数，aa 表示 3 × 3 高斯预滤波。M640_16_aa 左侧扩 145 列，补齐到宽 800，三个 800 × 128 块从第 0、120、240 行开始，重叠 8 行。在视差空间线性融合。第一轮 300 帧为 11.03 Hz，后续复测 11.01 Hz。外围灰度真值来自相同两幅图的其他区域。
- [旧 LightStereo-S、StereoBM、混合与门控](records/alternative.json)。旧 S 约 13.87 Hz，StereoBM 约 8.33 Hz，初始混合约 7.63 Hz。后续 fast、gated 为 12.18、11.88 Hz。三幅近场实拍只有稀疏参考。

## 05 · S²M²-S 加速

[15 组 GPU eager 与 CUDA Graph](data/s2_gpu.csv) · [10 组板端改写与 Mali 对照](data/s2_board.csv) · [18 组分辨率和采样策略](data/s2_scale.csv)

1. CH128NTR1 权重，424 × 240 实际输出，网络输入 544 × 256。最初三次细化版中位数 4667.6 ms，4,701 ms 是 P95。一次细化、归一化改写、近似激活和减少无用输出逐步提高到 0.565 Hz，首段 INT8 反而降到 0.452 Hz。
2. 把两段注意力交给 Mali-G610 OpenCL，将全局细化卷积和两处融合交给 RKNN，峰值约 0.885 Hz。一轮只有 12 帧。单看五个关键段的平均耗时合计约 536 ms，超出 100 ms。不同方案不共享相同细化次数和算子精度。
3. 同视场缩至 78 × 44 曾达到 10.34 Hz，但 EPE 2.065 px，边缘 Bad2 66.03%。该设置低于项目最低分辨率。面积插值、纵向增加采样和超采样也单独归档。

[主机记录](records/s2_host.json) · [计算量和改写消融](records/s2_rewrite.json) · [分辨率逐帧记录](records/s2_scale.json) · [Mali 各阶段](records/mali.json)

## 06 · CIRNet 从 3.42 Hz 到单帧 10 Hz 以上

[不同子图和混合精度](records/cir_variants.json) · [10 组吞吐与延迟](data/cir_pipeline.csv) · [各阶段耗时](data/cir_fast.csv) · [模拟验证](records/cir_sim.json)

| 424 × 240，四次更新 | 回放 Hz | 单帧中位延迟 ms |
| --- | ---: | ---: |
| 初版分段 FP16 | 3.42 | 292.05 |
| 原生缓冲区 FP16 | 6.66 | 149.98 |
| FP16 三帧并行，饱和输入 | 13.10 | 228.14 |
| 混合 INT8，单帧三核 | 10.59 | 94.39 |
| 优化 FP16，单帧三核 | 10.85 | 92.42 |

`124` 表示三个独立核掩码 1、2、4 并行处理不同帧，`7` 表示三个核共同处理一帧。requested_hz 为 0 表示饱和输入。age 为提交到完成的时延，gap 为输出间隔。f 和 q 分别表示浮点和量化子图。后续 fast 将初始匹配和末端上采样部分转移到 NEON。分阶段中位数不宜相加当作总耗时。[并行记录](records/cir_pipeline.json) · [优化消融与首次验收](records/cir_fast.json) · [最终公开版复测](../README.md)

## 07 · 103 对质量复查

| 模型 | 21 场景 EPE px | Bad2 | 边缘 Bad2 | 与 55 对相机参考深度的绝对差中位数 cm |
| --- | ---: | ---: | ---: | ---: |
| CIRNet FP16 | 0.886 | 3.94% | 18.32% | 0.32 |
| CIRNet 混合 INT8 | 1.138 | 6.50% | 19.72% | 0.78 |
| RAFT-Stereo realtime | 0.860 | 5.02% | 34.03% | 0.61 |
| S²M²-S 三次细化 | 0.581 | 1.67% | 16.00% | 0.69 |

[103 对逐帧指标](data/cir_103.csv) · [分组汇总](records/cir_103.json) · [加速版 FP16 另测](../benchmarks/middlebury.csv)。ffff 是原 FP16，qqqf 是混合 INT8。A1 仅统计共同有效区的相对变化，FOD 使用 0.2–3 米内相机参考，MB 使用视差真值。空白表示该组无对应指标。所有实拍都没有独立稠密测距真值。

## 数据与复核

`records/` 是从历史记录提取的数值和配置标识，省去账号、路径、原始设备标识、时间戳和相机标定文件。部分大数组和非数值字段未收录。不同表有重叠，行数不能相加作为独立实验数。运行 `python experiments/build_tables.py` 可重建 21 张 CSV。运行 `python experiments/chart.py` 重建筛选图。上游代码、数据使用条件及板端复现范围见[研究工具](../research/README.md)。
