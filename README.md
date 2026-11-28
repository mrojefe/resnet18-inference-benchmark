# ResNet-18 CPU vs. GPU Inference Deployment Benchmark

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Opset%2017-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-CPU%20Runtime-0068B5?logo=intel&logoColor=white)](https://docs.openvino.ai/)
[![CUDA](https://img.shields.io/badge/CUDA-NVIDIA%20Tesla%20T4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

An empirical ML systems engineering benchmark comparing **four inference deployment pipelines** for **ResNet-18 (`IMAGENET1K_V1`)** across **CPU** and **NVIDIA Tesla T4 GPU** runtimes.

### Executive Summary

- **1,174× End-to-End Speedup**: PyTorch 2 `torch.compile` (Inductor/Triton on CUDA) executes a 50-image batch in **4.49 ± 0.13 ms** (**11,132.82 img/s**), outperforming CPU `torch.compile` by **1,174.2×** and CPU OpenVINO by **759.6×**.
- **2.9% Latency CV (Lowest Jitter)**: GPU-resident Triton-compiled execution achieves sub-3% run-to-run variance, versus **17.0%** on ONNX Runtime CUDA (host-device NumPy copies) and **33.1%** on CPU Inductor.
- **100.0% Top-1 Prediction Parity**: All four pipelines match eager PyTorch reference logits on every image (`50/50` exact Top-1 agreement).
- **Best CPU Runtime**: Native **OpenVINO Runtime (`oneDNN`)** beats CPU `torch.compile` by **1.55×** with **2.7× lower relative variance** (`12.2%` vs. `33.1%` CV).

---

## Architecture Overview

All four pipelines share an identical deterministic input batch (`(50, 3, 224, 224)`, FP32, `seed=42`) and validate Top-1 predictions against eager PyTorch before timing `1 warmup + 5 independent runs`.

```mermaid
flowchart LR
    A["CIFAR-10 Test Subset (50 imgs, seed=42)"] --> B["ImageNet Transforms (224x224, FP32)"]
    B --> C["Eager PyTorch ResNet-18 Reference"]
    C -->|"Top-1 Parity Baseline"| V["100.0% Top-1 Validation"]

    B --> P1["01. ONNX Export -> OpenVINO Core (CPU)"]
    B --> P2["02. PyTorch torch.compile Inductor (CPU)"]
    B --> P3["03. ONNX Export -> ORT GPU (TRT -> CUDA Fallback)"]
    B --> P4["04. PyTorch torch.compile Triton (GPU T4)"]

    P1 -->|"3,414.35 ms | 14.86 img/s"| V
    P2 -->|"5,277.90 ms | 10.52 img/s"| V
    P3 -->|"56.69 ms | 906.54 img/s"| V
    P4 -->|"4.49 ms | 11,132.82 img/s"| V
```

---

## Verified Benchmark Results

Evaluated on **50 fixed CIFAR-10 test images** (`indices 0..49`, `ResNet18_Weights.IMAGENET1K_V1.transforms()`, batch tensor shape `(50, 3, 224, 224)`), after `1` warm-up pass across `5` timed runs (`time.perf_counter()`, with explicit `torch.cuda.synchronize()` around PyTorch CUDA inference). Full raw statistics live in [`results/benchmark_summary.json`](results/benchmark_summary.json).

| Pipeline | Hardware | Active Runtime / Backend | Batch Latency (ms) | Per-Image (ms) | Min – Max (ms) | Throughput (img/s) | CV (%) | Speedup | Top-1 Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [`01_cpu_onnx_openvino`](notebooks/01_cpu_onnx_openvino.ipynb) | Colab CPU | Native OpenVINO (`oneDNN`) | 3,414.35 ± 416.81 | 68.29 | 2,995.85 – 4,045.39 | 14.86 ± 1.75 | 12.2% | 1.55× | 100.0% |
| [`02_cpu_torch_compile`](notebooks/02_cpu_torch_compile.ipynb) | Colab CPU | `torch.compile` (Inductor CPU) | 5,277.90 ± 1,744.93 | 105.56 | 3,398.75 – 7,713.21 | 10.52 ± 3.21 | 33.1% | 1.00× | 100.0% |
| [`03_gpu_onnx_tensorrt_cuda`](notebooks/03_gpu_onnx_tensorrt_cuda.ipynb) | NVIDIA T4 | ORT `CUDAExecutionProvider`\* | 56.69 ± 9.64 | 1.13 | 48.27 – 68.49 | 906.54 ± 144.30 | 17.0% | 93.1× | 100.0% |
| [`04_gpu_torch_compile_cuda`](notebooks/04_gpu_torch_compile_cuda.ipynb) | NVIDIA T4 | `torch.compile` (Triton / CUDA) | **4.49 ± 0.13** | **0.09** | **4.38 – 4.72** | **11,132.82 ± 311.48** | **2.9%** | **1,174.2×** | **100.0%** |

\* *Pipeline 03 requests `TensorrtExecutionProvider` (`trt_fp16_enable=True`) followed by `CUDAExecutionProvider`. Because `libnvinfer.so.10` is absent on stock Google Colab T4 images, ONNX Runtime cleanly falls back to `['CUDAExecutionProvider', 'CPUExecutionProvider']`.*

### Performance & Stability Visualizations

![ResNet-18 Batch Latency and Throughput Comparison](results/figures/latency_throughput_comparison.png)

![ResNet-18 Relative Speedup and Latency Stability](results/figures/speedup_stability_comparison.png)

---

## Systems Root-Cause Analysis

### 1. Why `torch.compile` (Triton/CUDA) Beats ORT CUDA by 12.6× (`4.49 ms` vs. `56.69 ms`)
Two distinct systems effects compound here:
1. **Host-to-Device (H2D) & Device-to-Host (D2H) PCIe Copies**: In `03_gpu_onnx_tensorrt_cuda.ipynb`, `sess.run(None, {"input": input_np})` accepts a host NumPy array (`(50, 3, 224, 224)` FP32 ≈ **30.1 MB**), forcing ONNX Runtime to copy the entire batch over PCIe into GPU VRAM and copy output logits back on every timed iteration. In `04_gpu_torch_compile_cuda.ipynb`, `images_gpu` is already GPU-resident (`images_batch.to("cuda")`), so timed runs measure pure GPU compute + synchronization.
2. **Missing TensorRT Shared Library & Kernel Fusion**: Without `libnvinfer.so.10`, ORT cannot build an FP16 TensorRT engine and falls back to unfused FP32 `CUDAExecutionProvider` cuDNN kernels. By contrast, PyTorch Inductor compiles fused Triton kernels and minimizes kernel launch overhead on the T4.
3. **Production Fix for ORT GPU**: Pre-allocating device buffers with ONNX Runtime **CUDA `IOBinding`** eliminates per-call NumPy H2D/D2H copies, and installing TensorRT (`libnvinfer.so.10`) unlocks FP16 Tensor Core fusion to close the gap with `torch.compile`.

### 2. Why Native OpenVINO Outperforms CPU `torch.compile` (`3,414 ms` vs. `5,278 ms`)
- **Graph-Level CPU Optimization**: OpenVINO's CPU plugin applies aggressive Conv+BatchNorm+ReLU folding, memory-layout packing (blocked `nChw8c`/`nChw16c` tensors), and `oneDNN` micro-kernels tuned for x86 AVX-512/AVX2 pipelines, delivering **1.55×** lower mean latency.
- **Shared-vCPU Contention & Stability**: Cloud CPU instances (2 shared vCPUs on Colab) exhibit high scheduling jitter under heavy OpenMP thread pools. OpenVINO's TBB thread scheduling keeps CV at **12.2%**, whereas Inductor CPU's runtime variance reaches **33.1%** (`3,399 ms` – `7,713 ms`).

---

## Hardware & Runtime Deployment Decision Matrix

| Deployment Scenario | Recommended Pipeline | Rationale |
| :--- | :--- | :--- |
| **High-throughput GPU microservice (PyTorch stack)** | `torch.compile` (Inductor/Triton + CUDA) | Lowest latency (`0.09 ms/img`), highest throughput (`11.1k img/s`), tightest tail jitter (`2.9%` CV), zero export friction. |
| **Cross-language / C++ / Triton Inference Server on GPU** | ONNX → TensorRT FP16 (or ORT CUDA + `IOBinding`) | Decouples serving from Python/PyTorch; requires system TensorRT (`libnvinfer`) and GPU `IOBinding` to avoid PCIe copy bottlenecks. |
| **Edge, x86 Server, or GPU-free Production CPU** | ONNX → Native OpenVINO Runtime (`CPU`) | **1.55×** faster and **2.7×** more predictable than CPU `torch.compile`; portable IR with straightforward INT8 post-training quantization path. |
| **Rapid PyTorch-only CPU Prototyping** | `torch.compile` (Inductor CPU) | Zero serialization step, but benchmark carefully against OpenVINO before committing to CPU production SLAs. |

---

## Repository Structure

```text
resnet18-inference-benchmark/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_cpu_onnx_openvino.ipynb          # PyTorch -> ONNX -> Native OpenVINO (CPU)
│   ├── 02_cpu_torch_compile.ipynb          # PyTorch -> torch.compile Inductor (CPU)
│   ├── 03_gpu_onnx_tensorrt_cuda.ipynb     # PyTorch -> ONNX -> ORT GPU (TRT -> CUDA fallback)
│   └── 04_gpu_torch_compile_cuda.ipynb     # PyTorch -> torch.compile Triton (GPU T4)
├── results/
│   ├── benchmark_summary.json              # Consolidated verified metrics from all 4 runs
│   └── figures/
│       ├── latency_throughput_comparison.png
│       └── speedup_stability_comparison.png
├── scripts/
│   └── plot_comparison.py                  # Reproducible Matplotlib chart generator
└── docs/
    └── technical-report-fr.pdf             # Original French technical report
```

---

## Reproduction

### 1. Regenerate Comparison Charts Locally
```bash
git clone https://github.com/mrojefe/resnet18-inference-benchmark.git
cd resnet18-inference-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install matplotlib numpy
python3 scripts/plot_comparison.py
```

### 2. Re-run the Benchmark Notebooks
- **CPU Pipelines (`01`, `02`)**: Install CPU dependencies (`pip install torch torchvision onnx openvino matplotlib numpy`) and run [`notebooks/01_cpu_onnx_openvino.ipynb`](notebooks/01_cpu_onnx_openvino.ipynb) and [`notebooks/02_cpu_torch_compile.ipynb`](notebooks/02_cpu_torch_compile.ipynb).
- **GPU Pipelines (`03`, `04`)**: Open [`notebooks/03_gpu_onnx_tensorrt_cuda.ipynb`](notebooks/03_gpu_onnx_tensorrt_cuda.ipynb) and [`notebooks/04_gpu_torch_compile_cuda.ipynb`](notebooks/04_gpu_torch_compile_cuda.ipynb) on a CUDA-capable host (e.g., Google Colab **T4 GPU** runtime) with `onnxruntime-gpu` installed.

---

*Original French academic technical report (EIGSI Casablanca): [docs/technical-report-fr.pdf](docs/technical-report-fr.pdf).*
