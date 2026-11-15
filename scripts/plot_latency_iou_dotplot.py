"""
scripts/plot_latency_iou_dotplot.py — Generate clean 4-model PPT dot plot (Latency vs. Burn IoU).

Reads measured NVIDIA A40 FP16 BS=4 wall-clock latency from
results/sata_topolora/latency_benchmark.json and plots the 4 core models:
  - ResNet-18 FCN (Scratch)
  - Prithvi-12L Distilled
  - Prithvi LoRA r=8 (Unmerged)
  - Prithvi 4:1 SATA + TopoLoRA
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "results" / "sata_topolora" / "latency_benchmark.json"
OUT_PATH = ROOT / "results" / "plots" / "slide_latency_vs_iou_dotplot.png"

# Verified 10% label-budget (seed=42) Burn IoU & benchmark keys
MODELS = [
    {
        "key": "resnet18_fcn",
        "label": "ResNet-18 FCN (Scratch)",
        "burn_iou": 0.6365,
        "color": "#4c78a8",
        "marker": "o",
        "size": 170,
        "dx": 0.9,
        "dy": -0.0025,
        "ha": "left",
        "va": "top",
        "note": None,
    },
    {
        "key": "prithvi_fcn_distill_12l",
        "label": "Prithvi-12L Distilled",
        "burn_iou": 0.6474,
        "color": "#0f9d58",
        "marker": "*",
        "size": 360,
        "dx": 1.2,
        "dy": -0.0035,
        "ha": "left",
        "va": "top",
        "note": "3.49× faster vs. LoRA",
    },
    {
        "key": "prithvi_fcn_lora_r8",
        "label": "Prithvi LoRA r=8 (Unmerged)",
        "burn_iou": 0.6727,
        "color": "#1d3557",
        "marker": "s",
        "size": 165,
        "dx": -1.1,
        "dy": 0.0015,
        "ha": "right",
        "va": "bottom",
        "note": None,
    },
    {
        "key": "prithvi_fcn_sata_topolora",
        "label": "Prithvi 4:1 SATA + TopoLoRA",
        "burn_iou": 0.6538,
        "color": "#e05a47",
        "marker": "D",
        "size": 155,
        "dx": -0.8,
        "dy": -0.0040,
        "ha": "right",
        "va": "top",
        "note": "-20.9% GFLOPs (no SDPA + gather)",
    },
]


def main():
    with open(BENCH_JSON) as f:
        bench = json.load(f)["models"]

    pts = []
    for m in MODELS:
        bs4 = bench[m["key"]]["latency"]["bs_4"]
        ms = float(bs4["ms_per_image"])
        ips = float(bs4["throughput_imgs_per_s"])
        pts.append({**m, "ms": ms, "ips": ips})

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Pareto frontier through the 3 Pareto-optimal models
    pareto = [pts[0], pts[1], pts[2]]
    ax.plot(
        [p["ms"] for p in pareto],
        [p["burn_iou"] for p in pareto],
        linestyle="--",
        linewidth=1.6,
        color="#8d99ae",
        alpha=0.75,
        zorder=1,
        label="Latency-Accuracy Pareto Frontier",
    )

    for p in pts:
        ax.scatter(
            p["ms"],
            p["burn_iou"],
            s=p["size"],
            c=p["color"],
            marker=p["marker"],
            edgecolors="#1b1b1b",
            linewidths=1.2,
            zorder=4,
        )
        lines = [p["label"], f"{p['ms']:.2f} ms/img | IoU: {p['burn_iou']:.4f}"]
        if p["note"]:
            lines.append(p["note"])
        txt = "\n".join(lines)
        ax.annotate(
            txt,
            xy=(p["ms"], p["burn_iou"]),
            xytext=(p["ms"] + p["dx"], p["burn_iou"] + p["dy"]),
            ha=p["ha"],
            va=p["va"],
            fontsize=9.8,
            fontweight="bold" if p["key"] == "prithvi_fcn_distill_12l" else "normal",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#eefaf3" if p["key"] == "prithvi_fcn_distill_12l" else "#f8f9fa",
                edgecolor=p["color"],
                linewidth=1.3 if p["key"] == "prithvi_fcn_distill_12l" else 0.9,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=p["color"],
                linewidth=1.1,
                shrinkA=4,
                shrinkB=6,
            ),
            zorder=5,
        )

    ax.text(
        0.02,
        0.95,
        "← Faster  |  Higher Burn IoU ↑  (Ideal)",
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        color="#0b6e4f",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e6f4ea", edgecolor="#0f9d58", alpha=0.9),
    )

    ax.set_xlim(-0.5, 31.5)
    ax.set_ylim(0.624, 0.683)
    ax.set_xlabel("Inference Latency per Image (ms/img, BS=4 on NVIDIA A40, FP16 AMP)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Validation Burn IoU (10% Split)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_title(
        "Inference Latency vs. Burn IoU Trade-off (HLS Burn Scars, 10% Label Budget)",
        fontsize=13.5,
        fontweight="bold",
        pad=12,
    )

    ax.grid(True, linestyle=":", alpha=0.5, color="#adb5bd", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10.5)

    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-model dot plot to {OUT_PATH}")


if __name__ == "__main__":
    main()
