# Build and run

Run commands from the repository root. Only load trusted model files that match the exported shapes. The native kernels assume the tensor layouts of this specific graph.

## 1. Prepare the upstream model on Linux x86-64

Use Python 3.11. Fetch the [CIRNet source](https://github.com/haopengwang073/CIRNet/tree/6a4860022e1dea4d2ead48e89a2233caa2264c4f) and [general checkpoint](https://huggingface.co/haopengwang073/CIRNet). The exporter checks the checkpoint SHA-256 before loading it.

```sh
git clone https://github.com/haopengwang073/CIRNet.git third_party/CIRNet
git -C third_party/CIRNet checkout 6a4860022e1dea4d2ead48e89a2233caa2264c4f
mkdir -p weights
curl -fL https://huggingface.co/haopengwang073/CIRNet/resolve/44f75bbd043b17b1b4178fb0ece610f2e919c135/general_million_scaling.pth \
    -o weights/general_million_scaling.pth

python3.11 -m venv .venv-export
.venv-export/bin/python -m pip install -r tools/requirements.txt
.venv-export/bin/python tools/export.py --source third_party/CIRNet \
    --weights weights/general_million_scaling.pth
.venv-export/bin/python tools/optimize.py
```

The first script exports four ONNX stages. The second rewrites the graph and exposes tensors for the native kernels. The C++ runtime controls the four refinement steps. Changing just the Python model iteration count will not change this schedule.

## 2. Compile for RK3588

```sh
python3.11 -m venv .venv-rknn
.venv-rknn/bin/python -m pip install -r tools/requirements-rknn.txt
.venv-rknn/bin/python tools/compile.py
```

RKNN Toolkit2 2.3.2 declares PyTorch ≤ 2.4.0 and protobuf ≤ 4.25.4. The export tools use PyTorch 2.7.0 and a newer ONNX Runtime. The two environments above avoid conflicting package requirements. The measured build used a pre-existing environment with PyTorch 2.7.0, ONNX 1.16.1, ONNX Runtime 1.27.0 and Toolkit2 2.3.2. The two clean installations have not been tested from scratch.

The compiler can report operator target warnings. Check its exit status and verify all nine RKNN artifacts before running. Transfer the repository and the following generated files to the board, preserving their paths. Git ignores the generated files.

```text
build/opt/       feature.rknn  geometry.rknn  wide.rknn  loop.rknn
                 fine.rknn     logits.rknn    first.rknn
build/split544/  enc.rknn      end.rknn
```

## 3. Build the board runtime

The tested RK3588S used the AArch64 RKNN runtime 2.3.2 and NPU driver 0.9.8. Install a C++17 compiler with OpenMP, Python 3, NumPy and OpenCV. Use the [Rockchip runtime SDK](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknpu2/runtime/Linux/librknn_api) matching your board. The build uses its header and shared library.

```sh
git clone --depth 1 --branch v2.3.2 https://github.com/airockchip/rknn-toolkit2.git third_party/rknn-toolkit2
export RKNN_SDK="$PWD/third_party/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api"
export LD_LIBRARY_PATH="$RKNN_SDK/aarch64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sh runtime/build.sh

export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
for scene in wheel desk glare; do
    taskset -c 4-7 python3 runtime/stereo.py "samples/$scene/left.png" "samples/$scene/right.png" \
        --fb 17.952662056042673 --mode fast --frames 60 --output "output/$scene"
done
```

CPU affinity assumes cores 4–7 are the Cortex-A76 cluster. Adjust it for your board. Use `--mode strict` for the slower path. Compare each saved preview with `samples/<scene>/depth.png`. All three previews reproduced pixel for pixel on the test board. Changing the driver, compiler or hardware can change results. Each command warms up six times, then repeats one pair from RAM. Output files are replaced on subsequent runs with the same output directory.

## 4. Use your own camera

- For rectified 8-bit grayscale pairs, pass `--fb` with the rectified focal length in pixels multiplied by the baseline in metres. The pipeline assumes aligned epipolar rows and equal rectified principal points. It computes depth as `fx × baseline / disparity`.
- A 520 × 240 pair includes 96 real context columns on the left. The runtime pads each side by 12 pixels and each vertical border by 8 pixels. A 424 × 240 pair gets 60 pixels of horizontal padding on each side. Padding provides no extra matches. The engine always consumes 544 × 256 and returns 424 × 240.
- For raw grayscale pairs, replace `--fb` with `--maps calibration.npz`. Supply OpenCV fixed-point inverse maps for each camera at the rectified size. Store `lefti` and `righti` as int16 arrays of shape H × W × 2, `leftf` and `rightf` as uint16 interpolation maps, `leftv` and `rightv` as uint8 validity masks, and `fb` as a scalar. Use nonzero mask values for supported pixels. These maps depend on the individual stereo rig and raw resolution.
- Pixels with nonpositive disparity, invalid left support or a missing right correspondence at the nearest pixel to `x − disparity` receive NaN. This mask cannot detect every occlusion or matching error. The preview clips depth for display only.

Run `python3 -m unittest discover -s tests -v` with NumPy and OpenCV to check geometry and the archived timing summary without an NPU.
