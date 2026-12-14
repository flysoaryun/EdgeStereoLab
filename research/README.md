# 历史实验工具

[实验结果](../experiments/README.md) · [网络和权重](../experiments/models.md) · [CIRNet 部署](../docs/setup.md)

这里提供研究过程中可以独立使用的基准、转换和分析代码。完整的 CIRNet FP16 部署路径在仓库根目录。旧板端尝试使用过不同相机映射、运行时、驱动和模型划分，保留的程序不能一键还原所有历史配置。无需下载模型即可从项目根目录运行 `python experiments/build_tables.py` 和 `python -m unittest discover -s tests -v`。

## 主机基准

在本目录下创建 `sources`、`weights`、`models`、`data`、`results`。按需在 sources 下放置相应上游项目，使用各项目所需依赖。建议每个模型独立启动 Python 进程，避免同名 core 模块冲突。

| 目录 | 本轮使用的源码 |
| --- | --- |
| LiteAnyStereo | [9976f49](https://github.com/TomTomTommi/LiteAnyStereo/tree/9976f49e2fd31874fd1d14b68695d74ad178c957) |
| RAFT-Stereo | [6e93ed2](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506) |
| Fast-FoundationStereo | [476f424](https://github.com/NVlabs/Fast-FoundationStereo/tree/476f4249561f7c79ca707326954f9255643412a6) |
| s2m2 | [cbb5d16](https://github.com/junhong-3dv/s2m2/tree/cbb5d169981e3086be1f959db5a8a0f139adcb17) |

按[文件清单](../experiments/checkpoints.csv)将权重放在 weights 下。Fast-FoundationStereo 的序列化对象在 `weights/20-30-48/model_best_bp2_serialize.pth`，仅使用可信的上游文件，脚本会校验其 SHA-256。RAFT 的 reg_cuda 需要按上游说明编译 CUDA sampler。将 [Middlebury 2003](https://vision.middlebury.edu/stereo/data/scenes2003/) 的 im2.png、im6.png 和 disp2.png 分别放入 data/cones 与 data/teddy 两个目录。

在仓库根目录进入 research 后执行。每个命令只需要对应的项目、权重和数据。主机计时需要 CUDA。

```sh
cd research
mkdir -p sources weights models data results
python bench/compare.py las2l
python bench/compare.py raft_cuda
python bench/compare.py ffs
python bench/count_stereo_ops.py las2m
```

[compare.py](bench/compare.py)会写入每种分辨率的主机前向计时及还原后的视差。另一轮 448 × 208 掩码的[评分工具](bench/score.py)读取含 cones 和 teddy 两个数组的 NPZ，数组应保存该轮按原始像素单位换算的视差。若包含 S²M² 左侧额外 96 列，传入 `--extra96`。两轮裁剪规则互不兼容。

## LAS2 和 RAFT

在 research 下执行。环境与版本见 [CIRNet 配置](../docs/setup.md)。旧研究脚本有 RKNN 和 PyTorch 同进程调用，使用实测的混合环境。确保没有启用 Python 的 -O 优化，因为早期脚本依赖 assert 检查 SDK 返回值。

```sh
python bench/export_las2.py s 448 256 --activation fused --matmul
python bench/compile_rk.py models/las2_s_448x256_fused_mm.onnx --simulate
python bench/raft_split.py 320 192
```

- LAS2 通过卷积和矩阵乘重写相关性计算，激活近似会有误差。模拟器输出只验证转换结果。全 INT8 的 `--int8` 依赖上下游示例图片，和板端最终混合量化配置不同。
- [depth_pair.py](bench/depth_pair.py)将 LAS2 静态 ONNX 的视差换成米，支持左右主点差。输出含裁剪到两米的 64 × 48 观测示例。
- [raft_split.py](bench/raft_split.py)导出编码器、普通更新和最后更新。相关性采样和加权上采样留在 CPU。使用匹配的 Rockchip SDK 和板端运行库，按[部署指南](../docs/setup.md)设置 RKNN_SDK 和动态库路径。将编译好的模型和测试图复制到板上，在 research 下操作。

```sh
for name in rk_runner raft_blocks; do
    g++ -O3 -shared -fPIC -std=c++17 -I"$RKNN_SDK/include" "kernels/$name.cpp" \
        -L"$RKNN_SDK/aarch64" -lrknnrt -o "models/$name.so"
done
cd models
ln -s ../data/cones cones
ln -s ../data/teddy teddy
python3 ../bench/measure.py las2_s_448x256_fused_mm.rknn --cores 7 --rounds 30
python3 ../bench/raft_measure.py 320 192 --iters 7 --rounds 20
```

只使用由对应脚本生成的已知形状模型，文件名中的宽高应与实际张量一致。两种板测脚本需要工作目录下的共享库与测试图片。

## S²M²-S 分段实验

从 research 目录运行。实测导出使用 Python 3.11、PyTorch 2.7.0、onnxscript 0.7.1、ONNX 1.16.1。导出输入 544 × 256。首次运行请使用无同名模型文件的工作目录，已有初始 ONNX 时会复用它。

```sh
mkdir -p models
cd models
python ../s2m2/export.py
python ../s2m2/matmul.py
python ../s2m2/partition.py
python ../s2m2/fold.py
python ../s2m2/pool.py
for part in 1 8 10 15; do python ../s2m2/next.py "$part"; done
```

这些脚本依赖导出图的节点顺序和命名。它们将 Einsum 改写为 MatMul，按依赖保留视差路径，拆出 16 段，再近似部分激活并改写归一化。部分输出只为一次细化而保留。ONNX 结构检查不能保证数值等价。Mali 实验中的 [OpenCL 内核](kernels/attention.cl) 和 [主机接口](kernels/gpu.cpp)用于固定形状的注意力子图。运行需要特定布局的中间张量和权重，这里只提供内核源码。[混合实现耗时](../experiments/data/s2_board.csv)包含 CPU 回退与数据搬运。

## RealSense 抽帧

使用 rosbags 0.11.11、NumPy 和 OpenCV。支持 ROS1 bag 和未压缩 Cerberus 录像前缀。输出目录必须为新目录。

```sh
python bench/sample_pairs.py data/input.bag data/pairs --hz 2
```

默认读取 /camera_forward/infra1/image_rect_raw 和 /camera_forward/infra2/image_rect_raw，可用 --left 和 --right 指定话题。只接受 header.stamp 完全相同的左右图，每秒最多保存指定对数。缺失的右图不能由彩色或相机深度替代。样例验证中两个短片开头各匹配 25 对，2 Hz 抽出雪地 4 对、室内 2 对。建议按场景分割训练集和测试集。

| 来源 | 本轮处理 |
| --- | --- |
| [Cerberus](https://github.com/ShuoYangRobotics/Cerberus) | 左右目精确时间戳配对，另选 27 对用于扩测 |
| [D435i FOD](https://github.com/Victor-sck/Realsense_D435i_FOD_Dataset) | 索引核对 420 组，扩测选 55 组。研究用途，未重新发布原图 |
| [VID](https://github.com/ZJU-FAST-Lab/VID-Dataset) | 作为快速运动场景的候选，未计入实测 |

使用新设备应重新标定、核查时间同步与投射器状态。所有实验数据应遵守各来源的使用和再分发条件。
