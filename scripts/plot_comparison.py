#!/usr/bin/env python3
"""Generate publication-grade comparison charts from results/benchmark_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "results" / "benchmark_summary.json"
FIGURES_DIR = ROOT / "results" / "figures"

# Consistent high-contrast ML systems palette
COLORS = {
    "cpu_torch_compile": "#64748B",   # Slate (slowest baseline)
    "cpu_onnx_openvino": "#2563EB",   # Royal Blue (CPU winner)
    "gpu_onnx_tensorrt": "#D97706",   # Amber (GPU ORT CUDA fallback)
    "gpu_torch_compile": "#059669",   # Emerald (overall winner)
}

ORDER = [
    "cpu_torch_compile",
    "cpu_onnx_openvino",
    "gpu_onnx_tensorrt",
    "gpu_torch_compile",
]

DISPLAY_LABELS = {
    "cpu_torch_compile": "torch.compile\nInductor (CPU)",
    "cpu_onnx_openvino": "ONNX +\nOpenVINO (CPU)",
    "gpu_onnx_tensorrt": "ONNX +\nORT CUDA (T4)",
    "gpu_torch_compile": "torch.compile\nTriton (T4)",
}

HORIZONTAL_LABELS = {
    "cpu_torch_compile": "torch.compile Inductor (CPU)",
    "cpu_onnx_openvino": "ONNX + OpenVINO (CPU)",
    "gpu_onnx_tensorrt": "ONNX + ORT CUDA (GPU T4)",
    "gpu_torch_compile": "torch.compile Triton (GPU T4)",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#1E293B",
            "ytick.color": "#1E293B",
            "text.color": "#0F172A",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, which="major", linestyle="--", linewidth=0.7, alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_latency_throughput(pipelines: dict[str, dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    x = np.arange(len(ORDER))
    labels = [DISPLAY_LABELS[k] for k in ORDER]
    colors = [COLORS[k] for k in ORDER]

    # Left: Batch Latency (ms, log scale)
    lat_means = [pipelines[k]["latency_ms"]["mean"] for k in ORDER]
    lat_stds = [pipelines[k]["latency_ms"]["std"] for k in ORDER]

    ax = axes[0]
    bars = ax.bar(
        x,
        lat_means,
        yerr=lat_stds,
        width=0.56,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        capsize=5,
        error_kw={"ecolor": "#1E293B", "elinewidth": 1.3, "capthick": 1.3},
    )
    ax.set_yscale("log")
    ax.set_ylim(1.0, 35000.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Total Batch Latency for 50 Images (ms, log scale)")
    ax.set_title("Batch Inference Latency (Lower is Better)", pad=14)
    style_axes(ax, grid_axis="y")

    for bar, mean, std in zip(bars, lat_means, lat_stds):
        top = mean + std
        label_txt = f"{mean:,.2f} ms\n(±{std:,.2f})" if mean < 100 else f"{mean:,.0f} ms\n(±{std:,.0f})"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top * 1.22,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    # Right: Throughput (img/s, log scale)
    thr_means = [pipelines[k]["throughput_img_s"]["mean"] for k in ORDER]
    thr_stds = [pipelines[k]["throughput_img_s"]["std"] for k in ORDER]

    ax = axes[1]
    bars = ax.bar(
        x,
        thr_means,
        yerr=thr_stds,
        width=0.56,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        capsize=5,
        error_kw={"ecolor": "#1E293B", "elinewidth": 1.3, "capthick": 1.3},
    )
    ax.set_yscale("log")
    ax.set_ylim(1.0, 65000.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Mean Throughput (images/s, log scale)")
    ax.set_title("Inference Throughput (Higher is Better)", pad=14)
    style_axes(ax, grid_axis="y")

    for bar, mean, std in zip(bars, thr_means, thr_stds):
        top = mean + std
        label_txt = f"{mean:,.1f} img/s\n(±{std:,.1f})" if mean >= 100 else f"{mean:.2f} img/s\n(±{std:.2f})"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top * 1.24,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "ResNet-18 Inference Performance Across CPU & GPU Deployment Runtimes",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Workload: ResNet-18 (IMAGENET1K_V1) · 50 CIFAR-10 test images (224×224, seed=42) · 1 warmup + 5 measured runs · Error bars: ±1σ · Top-1 parity: 100.0%",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path = FIGURES_DIR / "latency_throughput_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_speedup_stability(pipelines: dict[str, dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300)
    y = np.arange(len(ORDER))
    labels = [HORIZONTAL_LABELS[k] for k in ORDER]
    colors = [COLORS[k] for k in ORDER]

    # Left: Relative Speedup vs Slowest CPU Baseline (log scale)
    speedups = [pipelines[k]["speedup_vs_slowest"] for k in ORDER]
    ax = axes[0]
    bars = ax.barh(
        y,
        speedups,
        height=0.55,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.7, 9000.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.2)
    ax.set_ylim(-0.55, 3.65)
    ax.set_xlabel("Relative Speedup vs. Slowest CPU Baseline (×, log scale)")
    ax.set_title("Relative Latency Speedup (Higher is Better)", pad=14)
    style_axes(ax, grid_axis="x")

    for bar, sp, key in zip(bars, speedups, ORDER):
        if key == "cpu_torch_compile":
            txt = "1.00× (baseline)"
        elif sp < 10:
            txt = f"{sp:.2f}×"
        elif sp < 100:
            txt = f"{sp:.1f}×"
        else:
            txt = f"{sp:,.1f}×"
        ax.text(
            sp * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            ha="left",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color="#0F172A",
        )

    # Right: Latency Stability (Coefficient of Variation, %)
    cvs = [pipelines[k]["cv_pct"] for k in ORDER]
    stds = [pipelines[k]["latency_ms"]["std"] for k in ORDER]
    ax = axes[1]
    bars = ax.barh(
        y,
        cvs,
        height=0.55,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
    )
    ax.set_xlim(0.0, 46.0)
    ax.set_ylim(-0.55, 3.65)
    ax.set_yticks(y)
    ax.set_yticklabels([""] * len(ORDER))
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Coefficient of Variation — CV = σ / μ (%)")
    ax.set_title("Latency Stability / Jitter (Lower is Better)", pad=14)
    style_axes(ax, grid_axis="x")

    ax.axvline(5.0, color="#059669", linestyle=":", linewidth=1.4, alpha=0.85)
    ax.text(
        5.8,
        3.48,
        "5% low-jitter guide",
        fontsize=8.8,
        color="#047857",
        va="center",
        ha="left",
    )

    for bar, cv, std in zip(bars, cvs, stds):
        std_txt = f"±{std:.2f} ms" if std < 10 else f"±{std:,.1f} ms"
        ax.text(
            cv + 0.9,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cv:.1f}%  ({std_txt})",
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "ResNet-18 Speedup Factor & Run-to-Run Latency Stability (5 Independent Runs)",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Baseline: PyTorch 2 torch.compile Inductor on CPU (5,277.90 ms) · Winner: torch.compile Triton on NVIDIA Tesla T4 (4.49 ms, 2.9% CV)",
        ha="center",
        fontsize=9.2,
        color="#475569",
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 0.93])
    out_path = FIGURES_DIR / "speedup_stability_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pipelines = {p["id"]: p for p in summary["pipelines"]}

    fig1 = plot_latency_throughput(pipelines)
    fig2 = plot_speedup_stability(pipelines)
    print(f"Generated: {fig1}")
    print(f"Generated: {fig2}")


if __name__ == "__main__":
    main()
