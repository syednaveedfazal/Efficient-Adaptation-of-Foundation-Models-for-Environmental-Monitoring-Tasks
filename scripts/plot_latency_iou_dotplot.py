"""
scripts/plot_latency_iou_dotplot.py — Generate clean 4-model PPT dot plot (Latency vs. Burn IoU).

Reads measured NVIDIA A40 BS=4 wall-clock latency from
results/sata_topolora/latency_benchmark.json and plots the 4 core models
with uniform circular markers, top-right model legend, and concise numeric
labels directly beside each dot.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "results" / "sata_topolora" / "latency_benchmark.json"
OUT_PATH = ROOT / "results" / "plots" / "slide_latency_vs_iou_dotplot.png"
OUT_PATH_NO_12L = ROOT / "results" / "plots" / "slide_latency_vs_iou_dotplot_no12l.png"

# Verified 10% label-budget (seed=42) Burn IoU & benchmark keys
MODELS = [
    {
        "key": "resnet18_fcn",
        "label": "ResNet-18 FCN (Scratch)",
        "burn_iou": 0.6365,
        "color": "#4c78a8",
        "dx": 0.7,
        "dy": -0.0018,
        "ha": "left",
        "va": "top",
    },
    {
        "key": "prithvi_fcn_distill_12l",
        "label": "Prithvi-12L Distilled",
        "burn_iou": 0.6474,
        "color": "#0f9d58",
        "dx": 0.8,
        "dy": -0.0022,
        "ha": "left",
        "va": "top",
    },
    {
        "key": "prithvi_fcn_lora_r8",
        "label": "Prithvi LoRA r=8 (Unmerged)",
        "burn_iou": 0.6727,
        "color": "#1d3557",
        "dx": -0.8,
        "dy": 0.0014,
        "ha": "right",
        "va": "bottom",
    },
    {
        "key": "prithvi_fcn_sata_topolora",
        "label": "Prithvi 4:1 SATA + TopoLoRA",
        "burn_iou": 0.6538,
        "color": "#e05a47",
        "dx": -0.8,
        "dy": -0.0018,
        "ha": "right",
        "va": "top",
    },
]


def render_dotplot(bench: dict, models: list, pareto_keys: list, out_path: Path):
    """Render clean circle dot plot for the specified models and save to `out_path`."""
    pts = []
    for m in models:
        bs4 = bench[m["key"]]["latency"]["bs_4"]
        pts.append({**m, "ms": float(bs4["ms_per_image"])})

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Subtle dashed Pareto frontier through the non-dominated models (not in legend)
    pts_by_key = {p["key"]: p for p in pts}
    pareto = [pts_by_key[k] for k in pareto_keys if k in pts_by_key]
    ax.plot(
        [p["ms"] for p in pareto],
        [p["burn_iou"] for p in pareto],
        linestyle="--",
        linewidth=1.5,
        color="#9aa5b1",
        alpha=0.75,
        zorder=1,
        label="_nolegend_",
    )

    for p in pts:
        ax.scatter(
            p["ms"],
            p["burn_iou"],
            s=200,
            c=p["color"],
            marker="o",
            edgecolors="#1b1b1b",
            linewidths=1.2,
            zorder=4,
            label=p["label"],
        )
        ax.text(
            p["ms"] + p["dx"],
            p["burn_iou"] + p["dy"],
            f"{p['ms']:.2f} ms | {p['burn_iou']:.4f}",
            ha=p["ha"],
            va=p["va"],
            fontsize=10.0,
            fontweight="bold",
            color="#1b1b1b",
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

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#ced4da",
        framealpha=0.96,
        fontsize=9.8,
        markerscale=0.85,
        borderpad=0.6,
        labelspacing=0.55,
    )

    ax.set_xlim(-0.5, 33.5)
    ax.set_ylim(0.625, 0.686)
    ax.set_xlabel("Inference Latency per Image (ms/img, BS=4 on NVIDIA A40)", fontsize=11.5, fontweight="bold", labelpad=8)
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dot plot to {out_path}")


def main():
    with open(BENCH_JSON) as f:
        bench = json.load(f)["models"]

    render_dotplot(
        bench=bench,
        models=MODELS,
        pareto_keys=["resnet18_fcn", "prithvi_fcn_distill_12l", "prithvi_fcn_lora_r8"],
        out_path=OUT_PATH,
    )
    render_dotplot(
        bench=bench,
        models=[m for m in MODELS if m["key"] != "prithvi_fcn_distill_12l"],
        pareto_keys=["resnet18_fcn", "prithvi_fcn_lora_r8"],
        out_path=OUT_PATH_NO_12L,
    )


if __name__ == "__main__":
    main()
