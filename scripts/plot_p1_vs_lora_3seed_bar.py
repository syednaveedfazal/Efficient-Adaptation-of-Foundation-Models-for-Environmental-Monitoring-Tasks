"""
scripts/plot_p1_vs_lora_3seed_bar.py — Publication-grade grouped bar chart comparing
Prithvi 24L LoRA r=8 vs. P1-Conservative {12, 16} + KD across all 3 seeds (42, 123, 456)
and 4 label budgets (1%, 10%, 25%, 100%) on HLS Burn Scars.
"""

import json
import os
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 123, 456]
BUDGETS = [
    ("001pct", "1%\n(5 scenes)"),
    ("010pct", "10%\n(54 scenes)"),
    ("025pct", "25%\n(135 scenes)"),
    ("100pct", "100%\n(540 scenes)"),
]


def load_data():
    lora_vals, p1_vals = [], []
    p1_lat_by_budget = []

    for b_key, _ in BUDGETS:
        l_list, p_list, ms_list = [], [], []
        for s in SEEDS:
            l_path = ROOT / f"results/metrics/prithvi_fcn_lora_r8_seed_{s}_split_{b_key}.json"
            p_path = ROOT / f"results/metrics/prithvi_fcn_sata_exp1b_ee_b12_16_seed_{s}_split_{b_key}.json"
            l_list.append(json.load(open(l_path))["metrics"]["burn_iou"])
            p_list.append(json.load(open(p_path))["metrics"]["burn_iou"])

            cands = [
                ROOT / f"results/sata_topolora/p1_ee_b12_16_seed_{s}_{b_key}_eval.json",
                ROOT / f"results/sata_topolora/p1_ee_b12_16_{b_key}_eval.json" if s == 42 else None,
                ROOT / "results/sata_topolora/p1_ee_b12_16_eval.json" if (s == 42 and b_key == "010pct") else None,
            ]
            ev_path = next((c for c in cands if c is not None and c.exists()), None)
            if ev_path is not None:
                ev = json.load(open(ev_path))
                np_runs = [r for r in ev["runs"] if "noprop" in r["tag"]]
                if np_runs:
                    ms_list.append(np_runs[0]["latency_bs4"]["mean_ms_per_image"])
        lora_vals.append(l_list)
        p1_vals.append(p_list)
        p1_lat_by_budget.append(statistics.mean(ms_list))

    lat_bench = json.load(open(ROOT / "results/sata_topolora/latency_benchmark.json"))
    lora_unfolded_ms = lat_bench["models"]["prithvi_fcn_lora_r8"]["latency"]["bs_4"]["ms_per_image"]
    lora_folded_ms = lat_bench["models"]["prithvi_fcn_24l_lora_folded"]["latency"]["bs_4"]["ms_per_image"]
    p1_active_ms = statistics.mean(p1_lat_by_budget[1:])  # 10%, 25%, 100%

    return lora_vals, p1_vals, p1_lat_by_budget, lora_unfolded_ms, lora_folded_ms, p1_active_ms


def main():
    lora_vals, p1_vals, p1_lat_by_budget, lora_unf_ms, lora_fld_ms, p1_act_ms = load_data()

    lora_means = [statistics.mean(v) for v in lora_vals]
    lora_stds = [statistics.stdev(v) for v in lora_vals]
    p1_means = [statistics.mean(v) for v in p1_vals]
    p1_stds = [statistics.stdev(v) for v in p1_vals]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(10.6, 6.2), dpi=220)
    x = np.arange(len(BUDGETS))
    width = 0.34

    c_lora = "#4C6A92"   # muted slate blue
    c_p1 = "#E06D3B"     # vibrant terracotta orange

    lora_label = (
        f"Prithvi 24L LoRA r=8 — "
        f"{lora_fld_ms:.2f} ms/img folded ({1000.0/lora_fld_ms:.1f} img/s) | "
        f"{lora_unf_ms:.2f} ms/img unfolded ({1000.0/lora_unf_ms:.1f} img/s)"
    )
    p1_label = (
        f"P1-Conservative {{12, 16}} + KD — "
        f"{p1_act_ms:.2f} ms/img folded ({1000.0/p1_act_ms:.1f} img/s, 10–100%; "
        f"{p1_lat_by_budget[0]:.2f} ms/img at 1%)"
    )

    bars_lora = ax.bar(
        x - width / 2,
        lora_means,
        width,
        yerr=lora_stds,
        capsize=5,
        error_kw={"elinewidth": 1.3, "ecolor": "#243447", "capthick": 1.3, "zorder": 4},
        color=c_lora,
        edgecolor="#243447",
        linewidth=0.9,
        alpha=0.92,
        label=lora_label,
        zorder=3,
    )
    bars_p1 = ax.bar(
        x + width / 2,
        p1_means,
        width,
        yerr=p1_stds,
        capsize=5,
        error_kw={"elinewidth": 1.3, "ecolor": "#6B2A0F", "capthick": 1.3, "zorder": 4},
        color=c_p1,
        edgecolor="#6B2A0F",
        linewidth=0.9,
        alpha=0.94,
        label=p1_label,
        zorder=3,
    )

    # Overlay individual seed dots (seeds 42, 123, 456) with tiny horizontal jitter
    seed_offsets = [-0.055, 0.0, 0.055]
    seed_markers = ["o", "s", "^"]
    for i in range(len(BUDGETS)):
        for s_idx, (off, mk) in enumerate(zip(seed_offsets, seed_markers)):
            ax.scatter(
                x[i] - width / 2 + off,
                lora_vals[i][s_idx],
                color="white",
                edgecolor="#1C2833",
                s=28,
                marker=mk,
                linewidth=1.1,
                zorder=5,
            )
            ax.scatter(
                x[i] + width / 2 + off,
                p1_vals[i][s_idx],
                color="white",
                edgecolor="#6B2A0F",
                s=28,
                marker=mk,
                linewidth=1.1,
                zorder=5,
            )

    # Value labels cleanly above each bar's top (max of mean+std and highest seed dot)
    for i in range(len(BUDGETS)):
        top_l = max(lora_means[i] + lora_stds[i], max(lora_vals[i]))
        top_p = max(p1_means[i] + p1_stds[i], max(p1_vals[i]))
        ax.text(
            x[i] - width / 2,
            top_l + 0.015,
            f"{lora_means[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#243447",
        )
        ax.text(
            x[i] + width / 2,
            top_p + 0.015,
            f"{p1_means[i]:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#A84318",
        )
        # Delta callout pill above the pair
        delta_pp = (p1_means[i] - lora_means[i]) * 100.0
        pair_top = max(top_l, top_p) + 0.058
        pill_bg = "#E8F6EE" if delta_pp >= 0 else "#FDEEE8"
        pill_fg = "#1B7A43" if delta_pp >= 0 else "#A84318"
        ax.text(
            x[i],
            pair_top,
            f"{delta_pp:+.2f} pp",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=pill_fg,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=pill_bg, edgecolor=pill_fg, linewidth=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in BUDGETS], fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Label Budget (Training Scenes)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Validation Burn IoU (↑)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylim(0.0, 1.02)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1))
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#8899A6", zorder=0)
    ax.set_axisbelow(True)

    ax.set_title(
        "Burn IoU vs. Label Budget Across 3 Seeds (42, 123, 456): Base LoRA r=8 vs. P1-Conservative",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )

    # Main legend at top-left (open area above 1% bars) + tiny seed-marker note
    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=8.7,
        title="Model & A40 FP16 AMP Inference Speed (BS=4)",
        title_fontsize=9.2,
    )
    leg.get_title().set_fontweight("bold")

    fig.text(
        0.5,
        0.012,
        "Bars = 3-seed mean ± 1 SD  |  Markers: ○ seed 42, □ seed 123, △ seed 456  |  P1 compute: 325–331 GFLOPs (-55%) at 10–100%",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#475569",
    )

    out_path = ROOT / "results/plots/p1_conservative_vs_lora_r8_3seed_bar.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0.045, 1, 1])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved bar chart to {out_path}")


if __name__ == "__main__":
    main()
