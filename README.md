# EdgeStereoLab

[中文说明](README_zh.md) · [Build and run](docs/setup.md) · [All 36 screening runs](benchmarks/screening.csv)

[**Model catalog**](experiments/models.md) · [**Experiment archive**](experiments/README.md) · [**38 visual comparisons and point clouds**](experiments/gallery/README.md) · [Research scripts](research/README.md)

The archive covers the initial GPU and RKNN comparisons, RealSense streams, fisheye rectification, near-field matching, S²M² on Mali, and the CIRNet optimization trials. The research notes are in Chinese. Tables and scripts use English field names.

Stereo depth on Rockchip RK3588S. This repository provides a fixed-shape [CIRNet](https://github.com/haopengwang073/CIRNet) deployment, three real stereo pairs, and measurements from experiments with CIRNet, LAS2, S²M², RAFT-Stereo and LightStereo.

**10.78 Hz on a fresh build** at 424 × 240 with four refinement steps. One stereo pair runs at a time across the three NPU cores. All 600 replay frames completed within 100 ms. Camera capture and publishing are outside that budget.

## Try the real inputs

| Rectified left image, including 96 extra columns | Fast FP16 depth |
| :--- | :--- |
| [![Chair and wheels](samples/wheel/left.png)](samples/wheel) | ![Chair depth](samples/wheel/depth.png) |
| [![Under a desk](samples/desk/left.png)](samples/desk) | ![Under-desk depth](samples/desk/depth.png) |
| [![Glare on a target](samples/glare/left.png)](samples/glare) | ![Target depth](samples/glare/depth.png) |

Click a left image for its stereo pair. The estimate covers the **rightmost 424 columns** of each left image. Bright means near, dark means far. All three previews share a logarithmic scale from 0.12 to 6 m. Blue-gray indicates an invalid estimate. The previews are predictions, with no measured ground truth for these scenes.

After [building the models and runtime](docs/setup.md), run this from the repository root on the board.

```sh
taskset -c 4-7 python3 runtime/stereo.py samples/wheel/left.png samples/wheel/right.png \
    --fb 17.952662056042673 --frames 60
```

The CLI writes `output/depth.npy` in metres and `output/preview.png`. The example calibration applies only to the included samples.

## How the four updates fit in 100 ms

The original four-update implementation took 292 ms per pair in the [initial screening](benchmarks/screening.csv). This deployment splits the network into RKNN subgraphs, binds compatible tensors to shared memory, and uses ARM NEON for local correlation lookups. The recurrent stages run once, twice and once respectively. The **fast** variant also computes the initial correlation volume and final weighted upsampling on the CPU. The **strict** variant retains the original RKNN encoder and output head. The two modes use FP16 NPU tensors and floating-point CPU arithmetic, without INT8 quantization. Fast mode uses a vector approximation for the exponential, so individual predictions can change.

| RK3588S replay | Frames | Hz | Median ms | P95 ms | Max ms | Over 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict | 60 | 7.13 | 140.74 | 142.39 | 143.64 | 60 |
| Fast | 600 | 10.85 | 92.42 | 93.92 | 95.77 | 0 |
| Strict, fresh build | 60 | 7.08 | 141.47 | 142.58 | 143.44 | 60 |
| Fast, fresh build | 600 | **10.78** | **93.04** | **94.75** | **96.94** | **0** |

![Original fast replay latency by frame](docs/latency.svg)

[Per-frame timings](benchmarks/latency.csv) cover the first two rows. The fresh build used the scripts here and newly compiled models. All six depth arrays per mode matched the corresponding original replay, including invalid pixels. Each run cycled through six grayscale 1920 × 1080 pairs in RAM after warm-up. Timing includes rectification, padding, inference, validity checks and metric conversion. It excludes capture, disk access, transport and display. The example command skips rectification because its images are already rectified.

## Quality across 103 stereo pairs

| Variant | Middlebury EPE (px) ↓ | Bad2 ↓ | Edge Bad2 ↓ | A1 depth change >10% ↓ | D435i median difference (cm) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FP16 | 0.8864 | 3.94% | 18.32% | reference | 0.320 |
| Fast FP16 | 0.8874 | 3.95% | 18.38% | 0.0063% | 0.320 |
| Mixed INT8 | 1.1377 | 6.50% | 19.72% | 19.41% | 0.781 |

[Aggregate data](benchmarks/quality.csv) · [All 21 Middlebury scenes](benchmarks/middlebury.csv) · [Protocol and limitations](benchmarks/README.md)

The scene table shows a large regression on **Midd1** with quantization. Its mean absolute disparity error rose from 0.521 px to 3.497 px. Fast FP16 reached 0.522 px. Small aggregate changes can still hide large local errors. Only the Middlebury columns use disparity ground truth.

This repository provides the two FP16 inference paths. Other models and mixed INT8 are comparison results only. Upstream source, weights, SDK binaries and external datasets remain with their respective providers. See the [build guide](docs/setup.md) for pinned dependencies.
