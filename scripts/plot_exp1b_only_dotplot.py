"""
scripts/plot_exp1b_only_dotplot.py — Clean single-experiment dot plot (Burn IoU vs. Inference Speed)
for ONLY Exp 1B Step 2 (prithvi_fcn_sata_attn_ffn_mlerp, r=8, Folded Weights) across 1%, 10%, 25%, 100%
label budgets (seed=42) on NVIDIA A40 (BS=1 & BS=4).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = ROOT / "results" / "sata_topolora" / "latency_benchmark.json"
METRICS_DIR = ROOT / "results" / "metrics"
OUT_PATH = ROOT / "results" / "plots" / "exp1b_mlerp_only_budgets_iou_vs_speed.png"

BENCH_KEY = "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded"
METRIC_PREFIX = "prithvi_fcn_sata_attn_ffn_mlerp"

BUDGETS = [
    ("001pct", "1% Budget (5 scenes)", "#d95f02"),
    ("010pct", "10% Budget (54 scenes)", "#2a9d8f"),
    ("025pct", "25% Budget (135 scenes)", "#457b9d"),
    ("100pct", "100% Budget (540 scenes)", "#1d3557"),
]


def main():
    with open(BENCH_JSON) as f:
        bench_entry = json.load(f)["models"][BENCH_KEY]["latency"]

    bs1 = bench_entry["bs_1"]
    bs4 = bench_entry["bs_4"]
    spd_bs1, ms_bs1 = float(bs1["throughput_imgs_per_s"]), float(bs1["ms_per_image"])
    spd_bs4, ms_bs4 = float(bs4["throughput_imgs_per_s"]), float(bs4["ms_per_image"])

    fig, ax = plt.subplots(figsize=(9.8, 6.0), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Vertical dashed reference lines for measured BS=1 and BS=4 speeds
    ax.axvline(spd_bs1, linestyle="--", linewidth=1.2, color="#b0bec5", alpha=0.85, zorder=1)
    ax.axvline(spd_bs4, linestyle="--", linewidth=1.2, color="#78909c", alpha=0.85, zorder=1)

    ax.text(
        spd_bs1,
        0.822,
        f"BS=1 Speed\n{spd_bs1:.1f} img/s ({ms_bs1:.2f} ms)",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#455a64",
    )
    ax.text(
        spd_bs4,
        0.822,
        f"BS=4 Speed\n{spd_bs4:.1f} img/s ({ms_bs4:.2f} ms)",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#1b1b1b",
    )

    budget_handles = []
    for pct, label, color in BUDGETS:
        mpath = METRICS_DIR / f"{METRIC_PREFIX}_seed_42_split_{pct}.json"
        with open(mpath) as mf:
            m = json.load(mf)["metrics"]
        burn_iou = float(m["burn_iou"])
        mean_iou = float(m["mean_iou"])
        pct_short = pct.replace("001pct", "1%").replace("010pct", "10%").replace("025pct", "25%").replace("100pct", "100%")

        # Connect BS=1 and BS=4 operating speeds for this budget
        ax.plot(
            [spd_bs1, spd_bs4],
            [burn_iou, burn_iou],
            linestyle="-",
            linewidth=2.2,
            color=color,
            alpha=0.55,
            zorder=2,
        )
        ax.scatter(
            spd_bs1,
            burn_iou,
            s=115,
            facecolor="#ffffff",
            edgecolor=color,
            linewidths=2.2,
            zorder=4,
        )
        sc = ax.scatter(
            spd_bs4,
            burn_iou,
            s=210,
            c=color,
            edgecolors="#1b1b1b",
            linewidths=1.2,
            zorder=5,
        )
        budget_handles.append((sc, f"{label}: Burn {burn_iou:.4f} | Mean {mean_iou:.4f}"))

        ax.text(
            spd_bs4 + 1.6,
            burn_iou,
            f"{pct_short}  |  Burn IoU {burn_iou:.4f}",
            ha="left",
            va="center",
            fontsize=10.0,
            fontweight="bold",
            color="#1b1b1b",
            zorder=6,
        )

    # Ideal direction pill top-right (well clear of both vertical speed headers)
    ax.text(
        0.985,
        0.96,
        "Faster  &  Higher Burn IoU  ↗",
        transform=ax.transAxes,
        fontsize=9.2,
        fontweight="bold",
        color="#0b6e4f",
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e6f4ea", edgecolor="#0f9d58", alpha=0.92),
    )

    # Marker legend for BS=1 vs BS=4 + budget legend placed cleanly in the empty middle band (y ~ 0.56)
    marker_handles = [
        (Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor="#37474f", markeredgewidth=2.0, markersize=8),
         f"Hollow = BS=1 ({spd_bs1:.1f} img/s)"),
        (Line2D([0], [0], marker="o", color="w", markerfacecolor="#37474f", markeredgecolor="#1b1b1b", markeredgewidth=1.2, markersize=9.5),
         f"Solid = BS=4 ({spd_bs4:.1f} img/s)"),
    ]
    all_handles = [h for h, _ in budget_handles] + [h for h, _ in marker_handles]
    all_labels = [l for _, l in budget_handles] + [l for _, l in marker_handles]

    ax.legend(
        all_handles,
        all_labels,
        loc="center right",
        bbox_to_anchor=(0.985, 0.34),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#ced4da",
        framealpha=0.96,
        fontsize=8.9,
        markerscale=0.82,
        borderpad=0.6,
        labelspacing=0.45,
    )

    ax.set_xlim(77.0, 141.0)
    ax.set_ylim(0.42, 0.895)
    ax.set_xlabel("Inference Speed (images/sec on NVIDIA A40, FP16 AMP)", fontsize=11.0, fontweight="bold", labelpad=8)
    ax.set_ylabel("Validation Burn IoU (264 Scenes, Seed 42)", fontsize=11.0, fontweight="bold", labelpad=8)
    ax.set_title(
        "Exp 1B Step 2 (4:1 SATA Attn+FFN + MLERP, Folded): Burn IoU vs. Inference Speed\nAcross 1%, 10%, 25%, and 100% Label Budgets",
        fontsize=12.4,
        fontweight="bold",
        pad=12,
    )

    ax.grid(True, linestyle=":", alpha=0.5, color="#adb5bd", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=10.0)

    plt.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean single-experiment dot plot to {OUT_PATH}")


if __name__ == "__main__":
    main()
