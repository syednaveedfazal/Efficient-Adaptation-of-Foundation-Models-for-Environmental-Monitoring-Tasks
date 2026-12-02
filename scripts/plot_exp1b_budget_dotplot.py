"""
scripts/plot_exp1b_budget_dotplot.py — 2x2 Dot Plot (Burn IoU vs. Inference Speed)
for Exp 1B Step 2 (prithvi_fcn_sata_attn_ffn_mlerp, r=8) across 1%, 10%, 25%, 100%
label budgets (seed=42) on NVIDIA A40 (BS=4).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "results" / "sata_topolora" / "latency_benchmark.json"
METRICS_DIR = ROOT / "results" / "metrics"
OUT_PATH = ROOT / "results" / "plots" / "exp1b_mlerp_budgets_latency_vs_iou_dotplot.png"

BUDGETS = [
    ("001pct", "1% Label Budget (5 Train Scenes)"),
    ("010pct", "10% Label Budget (54 Train Scenes)"),
    ("025pct", "25% Label Budget (135 Train Scenes)"),
    ("100pct", "100% Label Budget (540 Train Scenes)"),
]

MODELS = [
    {
        "bench_key": "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded",
        "metric_prefix": "prithvi_fcn_sata_attn_ffn_mlerp",
        "label": "Exp 1B: 4:1 SATA Attn+FFN + MLERP (Folded Weights)",
        "color": "#e05a47",
    },
    {
        "bench_key": "prithvi_fcn_24l_lora_folded",
        "metric_prefix": "prithvi_fcn_lora_r8",
        "label": "Prithvi 24L LoRA r=8 (Folded Weights)",
        "color": "#0f9d58",
    },
    {
        "bench_key": "unet_scratch",
        "metric_prefix": "unet_scratch",
        "label": "UNet (Baseline, Scratch)",
        "color": "#4c78a8",
    },
    {
        "bench_key": "prithvi_fcn_lora_r8",
        "metric_prefix": "prithvi_fcn_lora_r8",
        "label": "Prithvi LoRA r=8 (Unmerged)",
        "color": "#1d3557",
    },
]

# Per-budget custom text offsets (dx, dy_frac_of_span, ha, va) so zero labels overlap
LABEL_LAYOUT = {
    "001pct": {
        "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded": (-0.55, 0.05, "right", "bottom"),
        "prithvi_fcn_24l_lora_folded":                    (0.0,  -0.08, "center", "top"),
        "unet_scratch":                                   (0.0,   0.08, "center", "bottom"),
        "prithvi_fcn_lora_r8":                            (0.0,   0.08, "center", "bottom"),
    },
    "010pct": {
        "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded": (-0.55, -0.04, "right", "top"),
        "prithvi_fcn_24l_lora_folded":                    (0.0,   0.07, "center", "bottom"),
        "unet_scratch":                                   (0.0,  -0.07, "center", "top"),
        "prithvi_fcn_lora_r8":                            (-0.55, 0.05, "right", "bottom"),
    },
    "025pct": {
        "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded": (-0.55, -0.04, "right", "top"),
        "prithvi_fcn_24l_lora_folded":                    (0.0,   0.07, "center", "bottom"),
        "unet_scratch":                                   (0.0,  -0.07, "center", "top"),
        "prithvi_fcn_lora_r8":                            (-0.55, 0.05, "right", "bottom"),
    },
    "100pct": {
        "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded": (-0.55, -0.04, "right", "top"),
        "prithvi_fcn_24l_lora_folded":                    (0.0,   0.07, "center", "bottom"),
        "unet_scratch":                                   (0.0,  -0.07, "center", "top"),
        "prithvi_fcn_lora_r8":                            (-0.55, 0.05, "right", "bottom"),
    },
}


def compute_pareto_front(pts: list) -> list:
    """Return points sorted by ascending latency that are not dominated in (min ms, max burn_iou)."""
    pts_sorted = sorted(pts, key=lambda p: (p["ms"], -p["burn_iou"]))
    front = []
    best_iou = -1.0
    for p in pts_sorted:
        if p["burn_iou"] > best_iou:
            front.append(p)
            best_iou = p["burn_iou"]
    return front


def main():
    with open(BENCH_JSON) as f:
        bench = json.load(f)["models"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=300, sharex=True)
    fig.patch.set_facecolor("#ffffff")

    legend_handles = None
    legend_labels = None

    for ax, (pct, title) in zip(axes.flat, BUDGETS):
        ax.set_facecolor("#ffffff")
        pts = []
        for m in MODELS:
            ms = float(bench[m["bench_key"]]["latency"]["bs_4"]["ms_per_image"])
            mpath = METRICS_DIR / f"{m['metric_prefix']}_seed_42_split_{pct}.json"
            with open(mpath) as mf:
                burn_iou = float(json.load(mf)["metrics"]["burn_iou"])
            pts.append({**m, "ms": ms, "burn_iou": burn_iou})

        ious = [p["burn_iou"] for p in pts]
        y_min, y_max = min(ious), max(ious)
        span = max(0.04, y_max - y_min)
        y_lo = y_min - 0.24 * span
        y_hi = y_max + 0.30 * span

        # Dashed Pareto frontier
        pareto = compute_pareto_front(pts)
        if len(pareto) >= 2:
            ax.plot(
                [p["ms"] for p in pareto],
                [p["burn_iou"] for p in pareto],
                linestyle="--",
                linewidth=1.5,
                color="#9aa5b1",
                alpha=0.8,
                zorder=1,
                label="_nolegend_",
            )

        handles, labels = [], []
        layout = LABEL_LAYOUT[pct]
        for p in pts:
            sc = ax.scatter(
                p["ms"],
                p["burn_iou"],
                s=185,
                c=p["color"],
                marker="o",
                edgecolors="#1b1b1b",
                linewidths=1.2,
                zorder=4,
                label=p["label"],
            )
            handles.append(sc)
            labels.append(p["label"])

            dx, dy_frac, ha, va = layout[p["bench_key"]]
            ax.text(
                p["ms"] + dx,
                p["burn_iou"] + dy_frac * span,
                f"{p['ms']:.2f} ms | {p['burn_iou']:.4f}",
                ha=ha,
                va=va,
                fontsize=9.3,
                fontweight="bold",
                color="#1b1b1b",
                zorder=5,
            )

        if legend_handles is None:
            legend_handles = handles
            legend_labels = labels

        ax.text(
            0.025,
            0.955,
            "← Faster  |  Higher Burn IoU ↑",
            transform=ax.transAxes,
            fontsize=8.6,
            fontweight="bold",
            color="#0b6e4f",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6f4ea", edgecolor="#0f9d58", alpha=0.9),
        )

        ax.set_xlim(1.5, 24.5)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.5, color="#adb5bd", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9.8)

    for ax in axes[1]:
        ax.set_xlabel("Inference Latency per Image (ms/img, BS=4 on NVIDIA A40)", fontsize=10.8, fontweight="bold", labelpad=6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Validation Burn IoU", fontsize=10.8, fontweight="bold", labelpad=6)

    fig.suptitle(
        "Burn IoU vs. Inference Speed Across Label Budgets (1%, 10%, 25%, 100% — Seed 42)",
        fontsize=14.0,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#ced4da",
        fontsize=9.8,
        markerscale=0.85,
        columnspacing=1.6,
        handletextpad=0.6,
    )

    fig.subplots_adjust(left=0.075, right=0.98, top=0.835, bottom=0.085, wspace=0.16, hspace=0.26)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-budget dot plot to {OUT_PATH}")


if __name__ == "__main__":
    main()
