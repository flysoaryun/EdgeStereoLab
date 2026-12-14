# 三个实拍场景的深度对比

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

## RK3588S · 424 × 240

**CIRNet · 0 updates** · 16.06 Hz · [`rk_cir0_424`](depth/rk_cir0_424.png)

![rk_cir0_424](preview/rk_cir0_424.png)

**StereoAnything-LightStereo-S** · 14.42 Hz · [`rk_sa_424`](depth/rk_sa_424.png)

![rk_sa_424](preview/rk_sa_424.png)

**LAS2-L** · 13.63 Hz · [`lasL`](depth/lasL.png)

![lasL](preview/lasL.png)

**LightStereo-M** · 12.15 Hz · [`rk_lm_424`](depth/rk_lm_424.png)

![rk_lm_424](preview/rk_lm_424.png)

**CIRNet · 4 updates · fast FP16** · 10.85 Hz · [`fast`](depth/fast.png)

![fast](preview/fast.png)

**CIRNet · 4 updates · mixed INT8** · 10.59 Hz · [`mixed`](depth/mixed.png)

![mixed](preview/mixed.png)

**CIRNet · 1 update** · 5.75 Hz · [`rk_cir1_424`](depth/rk_cir1_424.png)

![rk_cir1_424](preview/rk_cir1_424.png)

**CIRNet · 2 updates** · 4.69 Hz · [`rk_cir2_424`](depth/rk_cir2_424.png)

![rk_cir2_424](preview/rk_cir2_424.png)

**CIRNet · 4 updates** · 3.42 Hz · [`rk_cir4_424`](depth/rk_cir4_424.png)

![rk_cir4_424](preview/rk_cir4_424.png)

**S²M²-S · 1 iteration** · 0.89 Hz · [`s2`](depth/s2.png)

![s2](preview/s2.png)

## RK3588S · 640 × 352

**LAS2-M** · 11.01 Hz · [`las`](depth/las.png)

![las](preview/las.png)

**StereoAnything-LightStereo-S** · 7.13 Hz · [`rk_sa_640`](depth/rk_sa_640.png)

![rk_sa_640](preview/rk_sa_640.png)

**CIRNet · 0 updates** · 6.47 Hz · [`rk_cir0_640`](depth/rk_cir0_640.png)

![rk_cir0_640](preview/rk_cir0_640.png)

**CIRNet · 1 update** · 2.67 Hz · [`rk_cir1_640`](depth/rk_cir1_640.png)

![rk_cir1_640](preview/rk_cir1_640.png)

**CIRNet · 2 updates** · 2.25 Hz · [`rk_cir2_640`](depth/rk_cir2_640.png)

![rk_cir2_640](preview/rk_cir2_640.png)

**CIRNet · 4 updates** · 1.71 Hz · [`rk_cir4_640`](depth/rk_cir4_640.png)

![rk_cir4_640](preview/rk_cir4_640.png)

## RTX 5090 Laptop · 424 × 240

**CIRNet · 0 updates** · 116.43 Hz · [`gpu_cir0_424`](depth/gpu_cir0_424.png)

![gpu_cir0_424](preview/gpu_cir0_424.png)

**LAS2-M** · 113.39 Hz · [`gpu_las2m_424`](depth/gpu_las2m_424.png)

![gpu_las2m_424](preview/gpu_las2m_424.png)

**StereoAnything-LightStereo-S** · 99.71 Hz · [`gpu_sa_424`](depth/gpu_sa_424.png)

![gpu_sa_424](preview/gpu_sa_424.png)

**CIRNet · 1 update** · 96.52 Hz · [`gpu_cir1_424`](depth/gpu_cir1_424.png)

![gpu_cir1_424](preview/gpu_cir1_424.png)

**CIRNet · 2 updates** · 87.31 Hz · [`gpu_cir2_424`](depth/gpu_cir2_424.png)

![gpu_cir2_424](preview/gpu_cir2_424.png)

**CIRNet · 4 updates** · 78.47 Hz · [`gpu_cir4_424`](depth/gpu_cir4_424.png)

![gpu_cir4_424](preview/gpu_cir4_424.png)

**LightStereo-M** · 74.78 Hz · [`gpu_lm_424`](depth/gpu_lm_424.png)

![gpu_lm_424](preview/gpu_lm_424.png)

**LAS2-L** · 72.58 Hz · [`gpu_las2l_424`](depth/gpu_las2l_424.png)

![gpu_las2l_424](preview/gpu_las2l_424.png)

**RAFT-Stereo · 7 iterations** · 69.60 Hz · [`gpu_raft_424`](depth/gpu_raft_424.png)

![gpu_raft_424](preview/gpu_raft_424.png)

**MSNet2D** · 36.84 Hz · [`gpu_ms_424`](depth/gpu_ms_424.png)

![gpu_ms_424](preview/gpu_ms_424.png)

**S²M²-S · 3 iterations** · 20.10 Hz · [`gpu_s2_424`](depth/gpu_s2_424.png)

![gpu_s2_424](preview/gpu_s2_424.png)

## RTX 5090 Laptop · 640 × 352

**CIRNet · 0 updates** · 93.79 Hz · [`gpu_cir0_640`](depth/gpu_cir0_640.png)

![gpu_cir0_640](preview/gpu_cir0_640.png)

**StereoAnything-LightStereo-S** · 83.85 Hz · [`gpu_sa_640`](depth/gpu_sa_640.png)

![gpu_sa_640](preview/gpu_sa_640.png)

**CIRNet · 1 update** · 75.44 Hz · [`gpu_cir1_640`](depth/gpu_cir1_640.png)

![gpu_cir1_640](preview/gpu_cir1_640.png)

**LAS2-M** · 73.40 Hz · [`gpu_las2m_640`](depth/gpu_las2m_640.png)

![gpu_las2m_640](preview/gpu_las2m_640.png)

**LightStereo-M** · 69.42 Hz · [`gpu_lm_640`](depth/gpu_lm_640.png)

![gpu_lm_640](preview/gpu_lm_640.png)

**CIRNet · 2 updates** · 62.07 Hz · [`gpu_cir2_640`](depth/gpu_cir2_640.png)

![gpu_cir2_640](preview/gpu_cir2_640.png)

**CIRNet · 4 updates** · 48.84 Hz · [`gpu_cir4_640`](depth/gpu_cir4_640.png)

![gpu_cir4_640](preview/gpu_cir4_640.png)

**RAFT-Stereo · 7 iterations** · 41.39 Hz · [`gpu_raft_640`](depth/gpu_raft_640.png)

![gpu_raft_640](preview/gpu_raft_640.png)

**LAS2-L** · 40.42 Hz · [`gpu_las2l_640`](depth/gpu_las2l_640.png)

![gpu_las2l_640](preview/gpu_las2l_640.png)

**MSNet2D** · 21.72 Hz · [`gpu_ms_640`](depth/gpu_ms_640.png)

![gpu_ms_640](preview/gpu_ms_640.png)

**S²M²-S · 3 iterations** · 11.41 Hz · [`gpu_s2_640`](depth/gpu_s2_640.png)

![gpu_s2_640](preview/gpu_s2_640.png)
