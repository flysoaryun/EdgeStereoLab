# Benchmark protocol

## Single-frame latency

[latency.csv](latency.csv) contains wall-clock durations in acquisition order within each replay. Six grayscale pairs were preloaded and cycled after six warm-up frames. Each call completes before the next begins. Frequency is the total number of calls divided by elapsed wall time. The median and tail values are percentiles of individual call durations. The original raw pairs and hardware-specific maps are excluded. The [sample pairs](../samples) are rectified inputs for functional checks.

## Quality study

[quality.csv](quality.csv) pools pixels within each dataset. [middlebury.csv](middlebury.csv) gives per-scene EPE. A simple average across scenes gives different weights to the valid pixels.

- **[Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/)**. 21 half-size pairs from views 1 and 5. Use a central 520 × 240 grayscale crop and score the last 424 columns. Convert the left disparity image to pixels by dividing by two. Keep positive ground truth with a supported right match. EPE is mean absolute disparity error. Bad2 counts errors above 2 px. An edge requires valid ground truth throughout a 5 × 5 window and a disparity range above 3 px.
- **[Cerberus A1](https://github.com/ShuoYangRobotics/Cerberus)**. 27 pairs, including 26 snow frames from one sequence and one indoor pair. Report the percentage of jointly valid pixels with absolute relative depth change above 10% versus original FP16. This measures agreement. Consecutive frames give limited scene diversity.
- **[D435i FOD](https://github.com/Victor-sck/Realsense_D435i_FOD_Dataset)**. 55 pairs. Report median absolute difference in centimetres against camera depth between 0.2 and 3 m, intersected with each model's valid mask. The reference has sensor errors and the evaluated pixels can vary by model.

A1 and D435i use padded 424 × 240 inputs. The original FP16 path is the quality reference. Mixed INT8 uses archived outputs. Model agreement on average does not guarantee reliable depth at every boundary. The real captures shipped here are independent of the 103-pair quality study.

## Stereo model screening

The [chart](../experiments/figures/screening.svg) combines 14 original board runs and [three additional four-update CIRNet configurations](cirnet_screening.csv) at 424 × 240. The latter rows pair accuracy on the same two RGB crops with previously recorded six-scene grayscale replay speeds. Look up each timing_run in [FP16 stage timings](../experiments/data/cir_fast.csv) or [mixed INT8 timings](../experiments/data/cir_pipeline.csv). Mixed INT8 uses the archived rk_qqqf3_424 predictions. We reran Fast FP16 and Strict FP16 on the RK3588S. The released build and the timed package produced identical disparity arrays for each corresponding mode. Strict also matched the original on both crops.

[screening.csv](screening.csv) contains 36 measurements at two resolutions on an RK3588S and an RTX 5090 Laptop GPU. The CIRNet rows precede the optimized runtime. LAS2-M on the board used an earlier tiled and filtered pipeline with additional vertical context. The board ran S²M²-S with one refinement and the GPU with three. GPU RAFT-Stereo used its realtime weights and seven iterations. Sample counts vary by run.

The accuracy columns here use only the central 448 × 208 crops of Middlebury Cones and Teddy. Predictions were mapped back to the original pixel grid. The region 84 ≤ x < 443 and 5 ≤ y < 203 contained 139,214 valid pixels including 16,056 edge pixels. The two-scene errors cannot be directly compared with the 21-scene study above.

### Reproduce the FP16 accuracy rows

Place the original 450 × 375 Middlebury images im2.png, im6.png and disp2.png in each of `research/data/cones` and `research/data/teddy`. Follow the [board setup](../docs/setup.md) through step 3, then run from the repository root.

```sh
for mode in fast strict; do
    taskset -c 4-7 python3 -m research.bench.cirnet_screen --mode "$mode" --output "output/$mode.npz"
    python3 research/bench/score.py "output/$mode.npz"
done
```

The accuracy script passes RGB directly to the native engine. It resizes each crop to 520 × 240, replicates the borders to 544 × 256, discards padding and 96 context columns, and rescales disparity by 448/520. The scorer evaluates the raw predictions before metric depth conversion. The standard camera CLI takes grayscale input. To redraw the chart from the published tables, run `python experiments/chart.py`.

Please follow the providers' usage terms for the datasets, weights and tools. This repository includes no external dataset frames.

## Opening in the calibration board

[Local measurements](../experiments/opening.csv) use the **glare** frame from the [depth gallery](../experiments/gallery/README.md). We selected the two regions after noticing the opening in the image. This is a diagnostic for a single scene, separate from the 103-pair evaluation.

The origin is the upper-left corner of the left 424 × 240 output after removing the 96 context columns. Use half-open bounds. Region A spans x = [291, 304), y = [8, 22) inside the opening. Region B spans the same x interval and y = [39, 51) on the board. For other resolutions, map the native pixel centers to this grid and select the same normalized regions. The 424 output has 182 and 156 samples. The 640 output has 400 and 360. Every selected sample has positive, finite stored depth.

The table reports each patch median in millimetres and their difference A − B, calculated before display rounding. The source PNGs store millimetre-rounded depth. The displayed colour maps share the same logarithmic scale as the full images. The opening is a physical feature and the plotted difference is a model prediction. There is no independent measurement of the background distance.

Run `python -m experiments.readme_figures` at the project root with NumPy, OpenCV, Pillow, Lato and DejaVu Sans Mono installed to regenerate the figures and CSV.
