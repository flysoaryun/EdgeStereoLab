# 双目深度网络清单

[实验总览](README.md) · [同场景效果对比](gallery/README.md) · [权重大小与 SHA-256](checkpoints.csv)

这里列出本轮研究用过或调研过的模型。表中 M 表示百万参数，MB 按十进制字节计。参数量来自加载对应权重后对模型参数逐项求和，文件大小还受精度、缓存张量、序列化格式影响。相同系列的论文统计口径、模型设置和部署文件大小可能不同。

## 加载过权重并完成推理的模型

| 模型与代码 | 参数 M | 权重 MB | 主机 GPU | RK3588S | 对应实验 |
| --- | ---: | ---: | --- | --- | --- |
| [LAS2-S](https://github.com/TomTomTommi/LiteAnyStereo) | 6.04 | 24.38 | 有 | 有 | [固定图、激活改写、FP16 和 INT8](data/rknn.csv) |
| [LAS2-M](https://github.com/TomTomTommi/LiteAnyStereo) | 10.39 | 41.93 | 有 | 有 | [分条、扩列、底部上下文](data/las_tiles.csv) |
| [LAS2-L](https://github.com/TomTomTommi/LiteAnyStereo) | 27.10 | 109.27 | 有 | 有 | [实机分辨率与标定](data/live.csv) |
| [LAS2-H](https://github.com/TomTomTommi/LiteAnyStereo) | 11.57 | 46.70 | 有 | 未测 | [4 次迭代](data/gpu.csv) |
| [RAFT-Stereo realtime](https://github.com/princeton-vl/RAFT-Stereo) | 9.87 | 39.60 | 有 | 有 | [7 次更新、reg 与 reg_cuda](data/gpu.csv)，[RKNN 分段](data/rknn.csv) |
| [Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) | 15.42 | 62.08 | 有 | 未测 | [20-30-48，4 次更新](data/ir_host.csv) |
| [S²M²-S](https://github.com/junhong-3dv/s2m2) | 26.50 | 107.45 | 有 | 有 | [CH128NTR1，CPU、NPU、Mali](data/s2_board.csv) |
| [CIRNet](https://github.com/haopengwang073/CIRNet) | 6.55 | 26.83 | 有 | 有 | [0、1、2、4 次更新](data/screen_detail.csv)，[FP16 加速](data/cir_fast.csv) |
| [StereoAnything-LightStereo-S](https://github.com/XiandaGuo/OpenStereo) | 3.44 | 14.13 | 有 | 有 | [新权重整图测试](data/screen_detail.csv) |
| [LightStereo-M](https://github.com/XiandaGuo/OpenStereo) | 7.64 | 31.32 | 有 | 有 | [SceneFlow 权重](data/screen_detail.csv) |
| [MSNet2D](https://github.com/cogsys-tuebingen/mobilestereonet) | 2.35 | 9.95 | 有 | 未测 | [OpenStereo 配置](data/screen_detail.csv) |

**另有旧版 [LightStereo-S](https://github.com/zz990099/lightstereo_cpp) 的 ONNX 板测**。520 列重采样到 512，输出 424 × 240，约 13.87 Hz。它和 StereoAnything 版使用不同权重。[旧版、StereoBM 和融合结果](records/alternative.json)单独保存。传统 OpenCV StereoBM、稀疏双向匹配和相机自带深度作为对照。

[ViSiR-Parkour 论文 §V.B](https://arxiv.org/pdf/2611.39105)使用两台朝前和朝下的 RealSense D435i。LAS2-L 在笔记本 RTX 3050 Ti 上以 TensorRT 处理每对 848 × 480 图像，随后降采样为策略输入。此处 GPU 实验用 RTX 5090 Laptop，板测用 RK3588S，计时范围与论文不同。LAS2 的 S、M、L 使用前馈推理，H 使用迭代，字母顺序不代表参数量或速度顺序。原始 LAS 和 LAS2 分属两代。

## 权重来源

- [LiteAnyStereoV2 权重](https://huggingface.co/tomtomtommi/LiteAnyStereoV2) · [LAS2 论文](https://arxiv.org/abs/2606.24457)
- [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) · [Fast-FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo) · [S²M²](https://github.com/junhong-3dv/s2m2)
- [CIRNet general](https://huggingface.co/haopengwang073/CIRNet) · [StereoAnything](https://huggingface.co/XiandaGuo/OpenStereo/tree/main/checkpoint/StereoAnything) · [LightStereo](https://huggingface.co/XiandaGuo/OpenStereo/tree/main/checkpoint/LightStereo) · [OpenStereo SceneFlow](https://huggingface.co/XiandaGuo/OpenStereo/tree/main/checkpoint/OpenStereo_SceneFlow)

## 调研和候选，未在本项目计时

这些链接记录当时的筛选方向。第三方提供的 ONNX 或特定芯片格式需要重新验证。未核实的性能数字不参与排名。

| 方向 | 来源 | 可继续验证的问题 |
| --- | --- | --- |
| CoEx | [作者仓库](https://github.com/antabangun/coex) | Top-K 回归和代价聚合在 RKNN 的开销 |
| HITNet | [第三方 ONNX 实现](https://github.com/ibaiGorordo/ONNX-HITNET-Stereo-Depth-estimation) | 近场搜索上限和贴地物体 |
| StereoNet | [ONNX](https://huggingface.co/qualcomm/StereoNet) · [训练实现](https://github.com/andrewlstewart/StereoNet_PyTorch) | 小模型对低纹理和细杆的保留程度 |
| FADNet 系列 | [OpenStereo](https://github.com/XiandaGuo/OpenStereo/blob/v2/docs/1.model_zoo.md) | 第二阶段残差细化的精度收益 |
| RT-IGEV / IGEV++ | [AXERA 资源](https://huggingface.co/AXERA-TECH/IGEV-plusplus) | 静态图中更新次数和采样算子 |
| CREStereo | [ONNX](https://huggingface.co/qualcomm/CREStereo) | 对轻微垂直残差的敏感性 |
| LiteMatch | [作者项目](https://github.com/Mdraqibkhan/Litematch) | 权重与推理实现的可复现性 |
| LAS2-S 的 RCDL 部署 | [第三方制品](https://huggingface.co/ruisv/rcdl-lite-any-stereo) | 独立运行时，需统一输入和端到端计时 |
| LAS 第一代、SGT | [LAS](https://github.com/TomTomTommi/LiteAnyStereo) · [SGT](https://github.com/TomTomTommi/SGT) | 跨代参考 |
| S²M²-L / XL | [S²M²](https://github.com/junhong-3dv/s2m2) | 更高精度的离线参考 |

论文图表中出现的 UniMatch、MoCha、CroCo、IGEV、Selective-IGEV、FoundationStereo 等仅作为文献对照。这里实测的是 Fast-FoundationStereo。图中 TFLOPs 表示运算量，不能直接换算成设备的毫秒数。
