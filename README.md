![EdgeStereoLab — Stereo depth on RK3588S. CIRNet FP16 at 10.85 Hz, 424 × 240. The point cloud is reconstructed from the chair scene.](docs/overview.png)

<p align="center">
  <a href="README_zh.md"><b>中文</b></a> &nbsp; · &nbsp;
  <a href="docs/setup.md"><b>Build &amp; run</b></a> &nbsp; · &nbsp;
  <a href="experiments/gallery/README.md"><b>Depth gallery</b></a> &nbsp; · &nbsp;
  <a href="experiments/models.md"><b>Model catalog</b></a> &nbsp; · &nbsp;
  <a href="experiments/README.md"><b>All experiments</b></a>
</p>

**EdgeStereoLab** benchmarks stereo depth for robots and provides a working [CIRNet](https://github.com/haopengwang073/CIRNet) runtime for the Rockchip RK3588S. It runs **four refinement steps at 424 × 240** on one stereo pair at a time, using all three NPU cores and ARM NEON.

The optimized FP16 build processed **600 consecutive pairs at 10.85 Hz**, each in under 100 ms. A fresh build from this repository repeated that result at **10.78 Hz**.

## Stereo depth above 10 Hz

![Rectified left images, fast FP16 predictions at 10.85 Hz and mixed INT8 predictions at 10.59 Hz. Columns show chair wheels, an under-desk view and a target in glare.](docs/cirnet.png)

Compare the small wheel behind the chair base, the thin legs under the desk and the opening at the top of the board. All three scenes share one logarithmic depth scale. **Light is near, dark is far, blue-gray is invalid.** The input row shows the same 424 columns as the depth maps. Each stereo pair includes 96 additional columns on the left for near-field matching.

[Chair pair](samples/wheel) · [Desk pair](samples/desk) · [Glare pair](samples/glare) · [38 configurations and 3D point clouds](experiments/gallery/README.md)

### 600 frames under 100 ms each

![600 sequential fast FP16 frames at 10.85 Hz. Median 92.42 ms, P95 93.92 ms and maximum 95.77 ms, all below the 100 ms budget.](docs/latency.svg)

| CIRNet · 4 updates | Pairs | Hz ↑ | Median | P95 | Worst | Over 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial FP16 | 60 | 3.42 | 292.05 ms | 294.60 ms | 295.83 ms | 60 |
| Strict FP16 | 60 | 7.13 | 140.74 ms | 142.39 ms | 143.64 ms | 60 |
| Mixed INT8 | 300 | 10.59 | 94.39 ms | 96.40 ms | 97.73 ms | 0 |
| **Fast FP16 · plotted above** | **600** | **10.85** | **92.42 ms** | **93.92 ms** | **95.77 ms** | **0** |
| Fast FP16 · fresh build | 600 | 10.78 | 93.04 ms | 94.75 ms | 96.94 ms | 0 |

After warm-up, the board cycled through six 1920 × 1080 grayscale pairs in memory. The timer covered rectification, padding, inference, validity checks and conversion to metres. Camera capture, transport, file access and display were excluded. The 600 frames measure repeatability on those six scenes.

[Per-frame trace](benchmarks/latency.csv) · [Stage timings](experiments/data/cir_fast.csv) · [Parallel throughput vs. latency](experiments/data/cir_pipeline.csv)

## Above 10 Hz on RK3588S · CIRNet and five baselines

The first two rows show the same scenes at 424 × 240. **Our default is CIRNet with four updates (Fast FP16, 10.85 Hz)**. Skipping refinement reaches **16.06 Hz**. Compare the front wheel and the thin legs under the desk.

![CIRNet with four updates at 10.85 Hz, followed by zero-update CIRNet, LightStereo-S, LAS2-L, LightStereo-M and LAS2-M on three scenes.](docs/over10.png)

Rows 2–6 show the five configurations that cleared 10 Hz in the initial screening, ordered by speed. Among those five, **LAS2-M** had the lowest disparity error on Cones and Teddy. It ran at 11.01 Hz with 640 × 352 output, shown here at reduced size. The [gallery](experiments/gallery/README.md) keeps the original resolution.

### How speed and accuracy compare

![17 RK3588S configurations. Highlighted CIRNet Fast FP16 delivers 10.85 Hz with four updates at 424 × 240 and 0.3030 px EPE.](experiments/figures/screening.svg)

With four updates at 424 × 240, **CIRNet rose from 3.42 to 10.85 Hz (3.17×)**. Mean absolute disparity error (EPE) stayed close to the original on the same Cones and Teddy crops, moving from **0.3034 to 0.3030 px**. Fast FP16 had the lowest EPE among the seven configurations above 10 Hz on this two-scene test.

The dashed line marks 10 Hz in a six-scene board replay. Shorter dark bars indicate lower error. The real scenes above have no dense ground truth.

[Three optimized CIRNet runs](benchmarks/cirnet_screening.csv) · [36 board and GPU runs](benchmarks/screening.csv) · [Edge and near-field metrics](experiments/data/screen_detail.csv) · [LAS2, RAFT-Stereo and S²M² studies](experiments/README.md)

## Where mixed INT8 preserves more detail

![The opening in the board. Fast FP16 predicts nearly equal depths at A and B. Mixed INT8, higher-resolution CIRNet, RAFT-Stereo and S²M²-S all put A farther away.](docs/opening.png)

At **A**, the camera sees through the opening. **B** is the board just below it. Fast FP16 puts the two patches only **1.3 cm** apart. Mixed INT8 separates them by **36.4 cm**, making the opening visible. Every pixel in the two measurement patches has a valid prediction.

The original FP16 model also flattens the opening at 424 × 240. At 640 × 352, the original four-update CIRNet separates the patches by **45.9 cm**, at **1.71 Hz** on the board. RAFT-Stereo and S²M²-S also recover the depth change. A small opening near an occluding edge can mix foreground and background matches. This example shows sensitivity to resolution and quantization. Without a range measurement we cannot tell which distance is closest.

[Patch measurements](experiments/opening.csv) · [How the regions were selected](benchmarks/README.md#opening-in-the-calibration-board)

## Why fast FP16 is the default

Across the larger evaluation, fast FP16 tracked the original more closely. On **Midd1**, mixed INT8 raised mean disparity error from **0.521 to 3.497 px**. Fast FP16 measured **0.522 px**.

| CIRNet variant | EPE ↓ | Bad2 ↓ | Edge Bad2 ↓ | A1 change >10% ↓ | D435i median gap ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FP16 | 0.8864 px | 3.94% | 18.32% | reference | 0.320 cm |
| **Fast FP16** | **0.8874 px** | **3.95%** | **18.38%** | **0.0063%** | **0.320 cm** |
| Mixed INT8 | 1.1377 px | 6.50% | 19.72% | 19.41% | 0.781 cm |

This separate **103-pair study** used three references. Only the Middlebury pairs have ground-truth disparity.

- **21 Middlebury scenes** measure EPE and the percentage of pixels with errors over 2 px, across the full valid region and at edges.
- **27 Cerberus A1 pairs** measure how often depth changes by more than 10% relative to original FP16 on jointly valid pixels.
- **55 RealSense D435i pairs** measure median absolute difference from camera depth between 0.2 and 3 m.

[All 103 pairs](experiments/data/cir_103.csv) · [Fast FP16 by scene](benchmarks/middlebury.csv) · [Evaluation protocol](benchmarks/README.md)

## Try it

**On a laptop** you can export the chair point cloud shown on the cover from the included depth data. From the repository root, with NumPy and OpenCV installed, run

```sh
python experiments/gallery/view.py --cloud fast --scene wheel --out chair.ply
```

**On RK3588S** follow the [build guide](docs/setup.md) to fetch the pinned model, compile the RKNN stages and build the runtime. Then run

```sh
taskset -c 4-7 python3 runtime/stereo.py samples/wheel/left.png samples/wheel/right.png \
    --fb 17.952662056042673 --frames 60
```

The CLI writes `output/depth.npy` in metres and `output/preview.png`. The samples are already rectified, so this command skips the remap included in the timing chart. For your own camera, replace `--fb` with rectified horizontal focal length in pixels times baseline in metres, or supply `--maps` for raw images.

<details>
<summary><b>How we reduced median latency from 292 to 92 ms</b></summary>

The runtime splits CIRNet into RKNN subgraphs, shares compatible tensor buffers and uses NEON for local correlation lookups. The strict path keeps the original encoder and output head in RKNN. The fast path also computes the initial matching costs and final weighted upsampling on the CPU. It uses FP16 NPU tensors and floating-point CPU accumulation with a vector approximation for the exponential. Individual predictions can change.

The fresh build reproduced the original depth values and invalid masks on all six pairs for each mode. Strict measured 7.08 Hz and fast measured 10.78 Hz. The modes are compared against their own earlier outputs.

[Native kernels](runtime/native) · [ONNX export and graph rewrites](tools) · [Runtime API](runtime/stereo.py)

</details>

The deployable paths here are CIRNet fast and strict FP16. Other models and mixed INT8 are archived experiments. Upstream projects provide their own weights, datasets and SDKs. The detailed research notes are in Chinese.

[Calibration and field of view](experiments/geometry.md) · [Research scripts](research/README.md) · [Checkpoint hashes](experiments/checkpoints.csv) · [Rebuild the figures](experiments/readme_figures.py)
