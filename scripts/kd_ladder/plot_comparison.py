"""
scripts/kd_ladder/plot_comparison.py — comparison figures for the 24L -> 12L depth/distillation study.

Reads results/metrics/*.json (test_metrics = held-out test split) plus the folded-model latency/FLOPs
benchmarks and writes PNG figures + a summary CSV/Markdown table.

    ~/.conda/envs/p29/bin/python scripts/kd_ladder/plot_comparison.py

HLS Burn Scars (2 classes, 512x512):  results/kd_ladder/figures/
SA-crop 5-class (256x256):            results/sa_crop/figures/   (baseline now; ladder arms appear once run)
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MET = ROOT / "results" / "metrics"
SEEDS = (42, 123, 456)

# ---- colour roles: neutral ink for the 24L reference, 3 categorical slots for the key 12L arms,
# recessive gray for the remaining KD variants (identity is also carried by the y-axis labels).
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
C_BLUE, C_ORANGE, C_AQUA, C_GRAY = "#257de0", "#f47230", "#00b894", "#a6a6a6"

# key, label, run prefix (HLS), colour, description
HLS_ARMS = [
    ("T", "24L LoRA r8 (baseline / teacher)", "kd_teacher_lora_r8", INK),
    ("C", "12L first-12, no KD", "kd_s3_first12_nokd", C_BLUE),
    ("S3f", "12L first-12 + KD", "kd_s3_first12_12l", C_ORANGE),
    ("S0", "12L strided, no KD", "kd_s0_12l_nokd", C_AQUA),
    ("S2", "12L strided + KL + feat", "kd_s2_12l_kl_feat", C_GRAY),
    ("S2m", "12L strided + KL + feat + mid", "kd_s2m_12l_kl_feat_mid", C_GRAY),
    ("S1", "12L strided + KL", "kd_s1_12l_kl", C_GRAY),
    ("S3o", "12L odd blocks + KD", "kd_s3_odd_12l", C_GRAY),
]
SA_ARMS = [  # Lean ladder on SA-crop; T = 24L LoRA r8 rerun with patience 30 (baseline and KD teacher)
    ("T", "24L LoRA r8 (baseline / teacher)", ["sa5_teacher_lora_r8"], INK),
    ("C", "12L first-12, no KD", ["sa5_c_first12_nokd"], C_BLUE),
    ("S3f", "12L first-12 + KD", ["sa5_s3_first12_12l"], C_ORANGE),
    ("S0", "12L strided, no KD", ["sa5_s0_12l_nokd"], C_AQUA),
]


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(prefix, budget):
    """{seed: json} for one run prefix at one label budget (e.g. '010')."""
    out = {}
    for s in SEEDS:
        p = MET / f"{prefix}_seed_{s}_split_{budget}pct.json"
        if p.exists():
            out[s] = json.loads(p.read_text())
    return out


def load_any(prefixes, budget):
    for pre in prefixes:
        r = load(pre, budget)
        if r:
            return r, pre
    return {}, None


def get(d, path):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


# ------------------------------------------------------------------ shared plotting helpers
def dot_panel(ax, rows, title, fmt="{:.3f}", ref=None, xlabel=None):
    """rows: list of (label, colour, [per-seed values]); one row per arm, seed dots + mean tick."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, col, vals) in zip(y, rows):
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = float(np.mean(vals))
        ax.plot([min(vals), max(vals)], [yi, yi], color=col, lw=2, alpha=0.35, solid_capstyle="round")
        ax.scatter(vals, [yi] * len(vals), s=22, color=col, alpha=0.55, edgecolor="white", lw=0.8, zorder=3)
        ax.scatter([m], [yi], s=70, marker="D", color=col, edgecolor="white", lw=1.2, zorder=4)
        ax.annotate(fmt.format(m), (m, yi), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK2)
    style(ax)
    # pad x so the mean labels stay inside
    lo, hi = ax.get_xlim()
    pad = (hi - lo) * 0.06
    ax.set_xlim(lo - pad, hi + pad)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


# ================================================================== HLS Burn Scars
def hls():
    out = ROOT / "results" / "kd_ladder" / "figures"
    lat = json.loads((ROOT / "results" / "kd_ladder" / "latency_a40.json").read_text())["models"]
    cost = {
        "24L": dict(gflops=lat["prithvi_24l_folded"]["uniform_fwd_gflops_2mac"],
                    bs1=lat["prithvi_24l_folded"]["bs1"]["ms_per_image_median_of_repeats"],
                    bs4=lat["prithvi_24l_folded"]["bs4"]["ms_per_image_median_of_repeats"],
                    thr=lat["prithvi_24l_folded"]["bs4"]["throughput_median_of_repeats"],
                    params=lat["prithvi_24l_folded"]["params"]),
        "12L": dict(gflops=lat["prithvi_12l_folded"]["uniform_fwd_gflops_2mac"],
                    bs1=lat["prithvi_12l_folded"]["bs1"]["ms_per_image_median_of_repeats"],
                    bs4=lat["prithvi_12l_folded"]["bs4"]["ms_per_image_median_of_repeats"],
                    thr=lat["prithvi_12l_folded"]["bs4"]["throughput_median_of_repeats"],
                    params=lat["prithvi_12l_folded"]["params"]),
    }
    data = {k: load(pre, "010") for k, _, pre, _ in HLS_ARMS}
    lab = {k: l for k, l, _, _ in HLS_ARMS}
    col = {k: c for k, _, _, c in HLS_ARMS}
    keys = [k for k, *_ in HLS_ARMS if data[k]]

    def vals(k, path, scale=1.0):
        return [get(data[k][s], path) * scale if get(data[k][s], path) is not None else None
                for s in SEEDS if s in data[k]]

    t_mean = np.mean(vals("T", "test_metrics.burn_iou_pooled"))

    # ---- summary table
    rows = []
    for k in keys:
        arch = "24L" if k == "T" else "12L"
        r = dict(arm=k, name=lab[k], n_seeds=len(data[k]))
        for name, path, sc in [
            ("test_burn_iou", "test_metrics.burn_iou_pooled", 1), ("test_miou", "test_metrics.mean_iou_pooled", 1),
            ("test_pixel_acc", "test_metrics.pixel_accuracy", 1), ("test_precision", "test_metrics.burn_precision", 1),
            ("test_recall", "test_metrics.burn_recall", 1), ("val_burn_iou", "metrics.burn_iou_pooled", 1),
            ("train_vram_mb", "hardware.max_memory_allocated_mb", 1),
            ("train_min", "hardware.training_duration_seconds", 1 / 60),
            ("trainable_M", "experiment.trainable_params", 1e-6)]:
            v = [x for x in vals(k, path, sc) if x is not None]
            r[name] = round(float(np.mean(v)), 4) if v else None
            r[name + "_sd"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None
        r.update(fwd_gflops=cost[arch]["gflops"], ms_img_bs1=cost[arch]["bs1"], ms_img_bs4=cost[arch]["bs4"],
                 img_per_s_bs4=cost[arch]["thr"], total_params_M=round(cost[arch]["params"] / 1e6, 1))
        rows.append(r)
    write_table(rows, out / "summary_hls_10pct", "HLS Burn Scars, 10% labels, pooled test IoU (val_test), "
                "mean of 3 seeds; cost = folded model, A40, FP16, 512x512")

    # ---- Fig 1: headline - test burn IoU per arm
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    dot_panel(ax, [(lab[k], col[k], vals(k, "test_metrics.burn_iou_pooled")) for k in keys],
              "HLS Burn Scars (10% labels): test burn IoU (pooled), 3 seeds",
              ref=t_mean, xlabel="burn IoU on held-out test  (◆ mean · ● seeds · dashed = 24L mean)")
    save(fig, out / "01_test_burn_iou_by_arm.png")

    # ---- Fig 2: accuracy vs cost (two separate panels, one axis each)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (ck, xl) in zip(axes, [("gflops", "forward GFLOPs / image (512×512)"),
                                    ("bs4", "latency ms / image, batch 4 (A40, FP16)")]):
        for k in keys:
            arch = "24L" if k == "T" else "12L"
            v = vals(k, "test_metrics.burn_iou_pooled")
            x = cost[arch][ck]
            key_arm = k in ("T", "C", "S3f", "S0")
            bars = k in ("T", "C")  # seed range only for the two arms being compared; 12L arms share one x
            ax.errorbar([x], [np.mean(v)],
                        yerr=[[np.mean(v) - min(v)], [max(v) - np.mean(v)]] if bars else None, fmt="o",
                        color=col[k], ms=8 if key_arm else 5, mec="white", mew=1.2, elinewidth=1.4,
                        capsize=0, alpha=1 if key_arm else 0.8, zorder=4 if key_arm else 3)
            if key_arm:
                ax.annotate(k if k != "T" else "24L", (x, np.mean(v)), xytext=(8, -3), textcoords="offset points",
                            fontsize=8, color=INK)
        ax.set_xlabel(xl, fontsize=8.5, color=INK2)
        style(ax, "both")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.15, hi + (hi - lo) * 0.15)
    axes[0].set_ylabel("test burn IoU (mean; bar = seed range for 24L and C)", fontsize=8.5, color=INK2)
    fig.suptitle("HLS: accuracy vs inference cost (12L arms share one cost point; gray = S1/S2/S2m/S3-odd)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out / "02_accuracy_vs_cost.png")

    # ---- Fig 3: metric grid (small multiples)
    panels = [("test burn IoU", "test_metrics.burn_iou_pooled", 1, "{:.3f}"),
              ("test mIoU", "test_metrics.mean_iou_pooled", 1, "{:.3f}"),
              ("test pixel accuracy", "test_metrics.pixel_accuracy", 1, "{:.4f}"),
              ("test burn precision", "test_metrics.burn_precision", 1, "{:.3f}"),
              ("test burn recall", "test_metrics.burn_recall", 1, "{:.3f}"),
              ("val burn IoU (selection split)", "metrics.burn_iou_pooled", 1, "{:.3f}"),
              ("train peak VRAM (GB)", "hardware.max_memory_allocated_mb", 1 / 1024, "{:.2f}"),
              ("train wall time (min)", "hardware.training_duration_seconds", 1 / 60, "{:.1f}"),
              ("trainable params (M)", "experiment.trainable_params", 1e-6, "{:.2f}")]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for i, (ax, (t, p, sc, f)) in enumerate(zip(axes.flat, panels)):
        dot_panel(ax, [(k, col[k], vals(k, p, sc)) for k in keys], t, fmt=f)
        if i % 3:
            ax.set_yticklabels([])
    fig.suptitle("HLS Burn Scars, 10% labels: all metrics per arm (◆ mean of 3 seeds, ● seeds)\n"
                 + "   ".join(f"{k} = {lab[k]}" for k in keys[:4]) + "\n"
                 + "   ".join(f"{k} = {lab[k]}" for k in keys[4:]),
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save(fig, out / "03_all_metrics_grid.png")

    # ---- Fig 4: paired per-seed contrasts
    contrasts = [("S0", "S1", "does KL help?"), ("S1", "S2", "add feature KD"), ("S2", "S3f", "strided -> first-12"),
                 ("S3f", "C", "first-12: drop KD"), ("S0", "C", "strided -> first-12 (no KD)"),
                 ("T", "C", "24L -> 12L first-12")]
    contrasts = [c for c in contrasts if data.get(c[0]) and data.get(c[1])]
    fig, axes = plt.subplots(1, len(contrasts), figsize=(2.3 * len(contrasts), 3.8), sharey=True)
    seed_mk = {42: "o", 123: "s", 456: "^"}
    for ax, (a, b, t) in zip(np.atleast_1d(axes), contrasts):
        diffs = []
        for s in SEEDS:
            if s in data[a] and s in data[b]:
                va, vb = (get(data[x][s], "test_metrics.burn_iou_pooled") for x in (a, b))
                diffs.append(vb - va)
                ax.plot([0, 1], [va, vb], color=INK2, lw=1, alpha=0.6)
                ax.scatter([0], [va], color=col[a], marker=seed_mk[s], s=40, edgecolor="white", zorder=3)
                ax.scatter([1], [vb], color=col[b], marker=seed_mk[s], s=40, edgecolor="white", zorder=3)
        wins = sum(d > 0 for d in diffs)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([a, b], fontsize=9, color=INK)
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(f"{t}\nΔ {np.mean(diffs) * 100:+.2f} pp · {b} wins {wins}/{len(diffs)}",
                     fontsize=8.5, color=INK)
        style(ax, "y")
    np.atleast_1d(axes)[0].set_ylabel("test burn IoU", fontsize=8.5, color=INK2)
    fig.suptitle("HLS paired seed comparisons (same seed joined; ● 42  ■ 123  ▲ 456). "
                 "Rule: adopt only with 3/3 wins and mean ≥ +0.5 pp", fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "04_paired_contrasts.png")

    # ---- Fig 5: efficiency 24L vs 12L
    eff = [("forward GFLOPs", "gflops", "{:.0f}"), ("latency ms/img, BS1", "bs1", "{:.2f}"),
           ("latency ms/img, BS4", "bs4", "{:.2f}"), ("throughput img/s, BS4", "thr", "{:.0f}"),
           ("params (M)", "params", "{:.0f}")]
    fig, axes = plt.subplots(1, len(eff) + 1, figsize=(15, 3.2))
    for ax, (t, k, f) in zip(axes, eff):
        v = [cost["24L"][k], cost["12L"][k]]
        if k == "params":
            v = [x / 1e6 for x in v]
        ax.bar([0, 1], v, width=0.55, color=[INK, C_BLUE])
        for i, x in enumerate(v):
            ax.annotate(f.format(x), (i, x), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)
        ax.set_title(f"{t}\n12L/24L = {v[1] / v[0]:.2f}×", fontsize=9, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["24L", "12L"], fontsize=9)
        ax.set_ylim(0, max(v) * 1.18)
        style(ax, "y")
    ax = axes[-1]
    tv = {k: np.mean(vals(k, "hardware.max_memory_allocated_mb", 1 / 1024)) for k in ("T", "C", "S3f")}
    ax.bar([0, 1, 2], list(tv.values()), width=0.55, color=[INK, C_BLUE, C_ORANGE])
    for i, x in enumerate(tv.values()):
        ax.annotate(f"{x:.1f}", (i, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["24L", "12L", "12L+KD"], fontsize=9)
    ax.set_title("train peak VRAM (GB)\nbatch 4, 512×512", fontsize=9, color=INK)
    ax.set_ylim(0, max(tv.values()) * 1.18)
    style(ax, "y")
    fig.suptitle("Inference / training cost: 24L LoRA vs 12L (LoRA folded, A40, FP16 AMP, 512×512)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "05_efficiency_24l_vs_12l.png")

    # ---- Fig 6: label budget 5% vs 10% (T vs C)
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for k, off in (("T", -0.06), ("C", 0.06)):
        means = []
        for xi, b in enumerate(("005", "010")):
            d = load(dict((kk, pre) for kk, _, pre, _ in HLS_ARMS)[k], b)
            v = [get(d[s], "test_metrics.burn_iou_pooled") for s in SEEDS if s in d]
            if v:
                ax.scatter([xi + off] * len(v), v, color=col[k], s=20, alpha=0.5, edgecolor="white")
                means.append((xi + off, np.mean(v)))
        if means:
            ax.plot(*zip(*means), color=col[k], lw=2, marker="D", ms=7, mec="white", label=lab[k])
            for x, m in means:
                ax.annotate(f"{m:.3f}", (x, m), xytext=(-28 if k == "T" else 6, 0), textcoords="offset points",
                            fontsize=8, va="center", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["5% labels", "10% labels"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("test burn IoU (pooled)", fontsize=8.5, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("HLS: does the 12L first-12 model hold up with fewer labels?", fontsize=10, color=INK, loc="left")
    style(ax, "y")
    save(fig, out / "06_label_budget_T_vs_C.png")


# ================================================================== SA-crop 5-class
SA_CLASSES = ["class 0: other / background", "class 1", "class 2", "class 3", "class 4"]
SA_BUDGETS = [("001", 1), ("010", 10), ("025", 25), ("100", 100)]


def sa_crop():
    out = ROOT / "results" / "sa_crop" / "figures"
    fl = json.loads((ROOT / "results" / "sa_crop" / "flops_cpu.json").read_text())
    gfl = {"24L": fl["24l_256"]["gflops"], "12L": fl["12l_256"]["gflops"]}
    lat_p = ROOT / "results" / "sa_crop" / "latency_a40_256.json"
    lat = json.loads(lat_p.read_text())["models"] if lat_p.exists() else None
    arch_of = lambda k: "24L" if k == "T" else "12L"
    lat_key = {"24L": "prithvi_24l_folded", "12L": "prithvi_12l_folded"}

    data = {}
    for k, name, prefixes, colr in SA_ARMS:
        for b, _ in SA_BUDGETS:
            d, _ = load_any(prefixes, b)
            if d:
                data[(k, b)] = d
    arms = [a for a in SA_ARMS if any((a[0], b) in data for b, _ in SA_BUDGETS)]
    lab = {a[0]: a[1] for a in arms}
    col = {a[0]: a[3] for a in arms}

    def vals(k, b, path, sc=1.0):
        d = data.get((k, b), {})
        v = [get(d[s], path) for s in SEEDS if s in d]
        return [x * sc for x in v if x is not None]

    # ---- summary table
    rows = []
    for k, *_ in arms:
        for b, pct in SA_BUDGETS:
            if (k, b) not in data:
                continue
            r = dict(arm=k, name=lab[k], budget_pct=pct, n_seeds=len(data[(k, b)]))
            for nm, path, sc in [("test_miou", "test_metrics.mean_iou_pooled", 1),
                                 ("test_crop_miou", "test_metrics.fg_miou_pooled", 1),
                                 ("test_pixel_acc", "test_metrics.pixel_accuracy", 1),
                                 *[(f"test_iou_c{c}", f"test_metrics.iou_pooled_c{c}", 1) for c in range(5)],
                                 ("val_miou", "metrics.mean_iou_pooled", 1),
                                 ("train_vram_mb", "hardware.max_memory_allocated_mb", 1),
                                 ("train_min", "hardware.training_duration_seconds", 1 / 60),
                                 ("trainable_M", "experiment.trainable_params", 1e-6)]:
                v = vals(k, b, path, sc)
                r[nm] = round(float(np.mean(v)), 4) if v else None
                r[nm + "_sd"] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None
            r["fwd_gflops_256"] = gfl[arch_of(k)]
            if lat:
                m = lat[lat_key[arch_of(k)]]
                r["ms_img_bs1"] = m["bs1"]["ms_per_image_median_of_repeats"]
                r["ms_img_bs8"] = m["bs8"]["ms_per_image_median_of_repeats"]
                r["img_per_s_bs8"] = m["bs8"]["throughput_median_of_repeats"]
            rows.append(r)
    write_table(rows, out / "summary_sa_crop", "SA-crop 5-class (m-SA-crop-type, 256x256): pooled IoU on the official "
                "test split (1000 chips), mean ± sd over 3 seeds. crop mIoU = classes 1-4. GFLOPs = folded forward "
                "at 256x256; latency = A40 FP16 folded")

    def curve_panel(ax, path, title, sc=1.0, delta=False):
        for k, *_ in arms:
            xs, ms = [], []
            for b, pct in SA_BUDGETS:
                v = vals(k, b, path, sc)
                if not v:
                    continue
                if delta:
                    ref = vals("T", b, path, sc)
                    if len(ref) != len(v):
                        continue
                    v = [(a - r) * 100 for a, r in zip(v, ref)]
                ax.scatter([pct] * len(v), v, color=col[k], s=16, alpha=0.4, edgecolor="white", zorder=3)
                xs.append(pct)
                ms.append(np.mean(v))
            ax.plot(xs, ms, color=col[k], lw=2, marker="D", ms=6, mec="white", label=lab[k], zorder=4)
        if delta:
            ax.axhline(0, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 25, 100])
        ax.set_xticklabels(["1%", "10%", "25%", "100%"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax, "y")

    # ---- Fig 1: accuracy vs label budget (absolute) + difference to 24L
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    curve_panel(axes[0, 0], "test_metrics.mean_iou_pooled", "test mIoU (5 classes)")
    curve_panel(axes[0, 1], "test_metrics.fg_miou_pooled", "test crop mIoU (classes 1-4)")
    curve_panel(axes[0, 2], "test_metrics.pixel_accuracy", "test pixel accuracy")
    curve_panel(axes[1, 0], "test_metrics.mean_iou_pooled", "test mIoU minus 24L, same seed (pp)", delta=True)
    curve_panel(axes[1, 1], "test_metrics.fg_miou_pooled", "test crop mIoU minus 24L, same seed (pp)", delta=True)
    curve_panel(axes[1, 2], "hardware.training_duration_seconds", "train wall time (min)", sc=1 / 60)
    for ax in axes[1]:
        ax.set_xlabel("label budget (of 3000 training chips)", fontsize=8.5, color=INK2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("SA-crop 5-class: accuracy vs label budget (◆ mean of 3 seeds, ● seeds; dashed = 24L)\n"
                 f"Forward cost at 256×256: 24L = {gfl['24L']:.1f} GFLOPs, 12L = {gfl['12L']:.1f} GFLOPs "
                 f"({gfl['12L'] / gfl['24L']:.2f}×)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, out / "01_label_budget_curves.png")

    if len(arms) < 2:
        return

    # ---- Fig 2: accuracy vs cost per budget
    xkeys = [("gflops", "forward GFLOPs / image (256×256)")]
    if lat:
        xkeys.append(("bs8", "latency ms / image, batch 8 (A40, FP16)"))
    fig, axes = plt.subplots(len(xkeys), 4, figsize=(16, 3.9 * len(xkeys)), squeeze=False)
    for r_i, (xk, xl) in enumerate(xkeys):
        for ax, (b, pct) in zip(axes[r_i], SA_BUDGETS):
            for k, *_ in arms:
                v = vals(k, b, "test_metrics.mean_iou_pooled")
                if not v:
                    continue
                a = arch_of(k)
                x = gfl[a] if xk == "gflops" else lat[lat_key[a]]["bs8"]["ms_per_image_median_of_repeats"]
                bars = k in ("T", "C", "S3f")
                ax.errorbar([x], [np.mean(v)], yerr=[[np.mean(v) - min(v)], [max(v) - np.mean(v)]] if bars else None,
                            fmt="o", color=col[k], ms=8, mec="white", elinewidth=1.3)
                ax.annotate("24L" if k == "T" else k, (x, np.mean(v)), xytext=(8, -3), textcoords="offset points",
                            fontsize=8, color=INK)
            lo, hi = ax.get_xlim()
            ax.set_xlim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.25)
            ax.set_title(f"{pct}% labels", fontsize=10, color=INK, loc="left")
            ax.set_xlabel(xl, fontsize=8.5, color=INK2)
            style(ax, "both")
        axes[r_i, 0].set_ylabel("test mIoU (mean; bar = seed range)", fontsize=8.5, color=INK2)
    fig.suptitle("SA-crop: accuracy vs inference cost (all 12L arms share one cost point)", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "02_accuracy_vs_cost.png")

    # ---- Fig 3: per-class IoU vs budget
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    for c, ax in enumerate(axes):
        curve_panel(ax, f"test_metrics.iou_pooled_c{c}", f"{SA_CLASSES[c]} IoU")
        ax.set_xlabel("label budget", fontsize=8.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("SA-crop: per-class test IoU (pooled), mean of 3 seeds. Class 0 = background + rare crops "
                 "(68.5% of test pixels)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "03_per_class_iou.png")

    # ---- Fig 4: paired contrasts per budget (per-seed differences)
    contrasts = [("T", "C", "first-12 (no KD) vs 24L"), ("C", "S3f", "add KD to first-12"),
                 ("T", "S3f", "first-12 + KD vs 24L"), ("S0", "C", "first-12 vs strided (no KD)")]
    seed_mk = {42: "o", 123: "s", 456: "^"}
    fig, axes = plt.subplots(1, len(contrasts), figsize=(16, 3.9), sharey=True)
    for ax, (a, bb, t) in zip(axes, contrasts):
        for xi, (b, pct) in enumerate(SA_BUDGETS):
            da, db = data.get((a, b), {}), data.get((bb, b), {})
            diffs = []
            for s in SEEDS:
                if s in da and s in db:
                    dlt = (get(db[s], "test_metrics.mean_iou_pooled") - get(da[s], "test_metrics.mean_iou_pooled")) * 100
                    diffs.append(dlt)
                    ax.scatter([xi + (s - 123) / 1500], [dlt], marker=seed_mk[s], s=30, color=col[bb], alpha=0.6,
                               edgecolor="white")
            if diffs:
                m = np.mean(diffs)
                ax.scatter([xi], [m], marker="_", s=400, color=INK, lw=2, zorder=4)
                ax.annotate(f"{m:+.2f}\n{sum(d > 0 for d in diffs)}/{len(diffs)}", (xi, max(diffs)),
                            xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        ax.axhline(0, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.6)
        ax.axhspan(-0.5, 0.5, color="#000000", alpha=0.04, lw=0)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{p}%" for _, p in SA_BUDGETS])
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(f"{t}\n({bb} − {a})", fontsize=9, color=INK)
        style(ax, "y")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + (hi - lo) * 0.12)
    axes[0].set_ylabel("Δ test mIoU, pp (same seed)", fontsize=8.5, color=INK2)
    fig.suptitle("SA-crop paired comparisons: ● 42 ■ 123 ▲ 456, bar = mean, label = mean pp and wins. "
                 "Shaded = ±0.5 pp (rule: adopt only with 3/3 wins and mean ≥ +0.5 pp)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out / "04_paired_contrasts.png")

    # ---- Fig 5: efficiency at 256x256
    if lat:
        L24, L12 = lat[lat_key["24L"]], lat[lat_key["12L"]]
        eff = [("forward GFLOPs", gfl["24L"], gfl["12L"], "{:.0f}"),
               ("latency ms/img, BS1", L24["bs1"]["ms_per_image_median_of_repeats"],
                L12["bs1"]["ms_per_image_median_of_repeats"], "{:.2f}"),
               ("latency ms/img, BS8", L24["bs8"]["ms_per_image_median_of_repeats"],
                L12["bs8"]["ms_per_image_median_of_repeats"], "{:.2f}"),
               ("throughput img/s, BS8", L24["bs8"]["throughput_median_of_repeats"],
                L12["bs8"]["throughput_median_of_repeats"], "{:.0f}"),
               ("params (M)", L24["params"] / 1e6, L12["params"] / 1e6, "{:.0f}")]
        fig, axes = plt.subplots(1, len(eff) + 1, figsize=(16, 3.3))
        for ax, (t, a, b2, f) in zip(axes, eff):
            ax.bar([0, 1], [a, b2], width=0.55, color=[INK, C_BLUE])
            for i, x in enumerate((a, b2)):
                ax.annotate(f.format(x), (i, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            ax.set_title(f"{t}\n12L/24L = {b2 / a:.2f}×", fontsize=9, color=INK)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["24L", "12L"])
            ax.set_ylim(0, max(a, b2) * 1.18)
            style(ax, "y")
        ax = axes[-1]
        tv = [np.mean(vals(k, "100", "hardware.max_memory_allocated_mb", 1 / 1024)) for k in ("T", "C", "S3f")]
        ax.bar([0, 1, 2], tv, width=0.55, color=[INK, C_BLUE, C_ORANGE])
        for i, x in enumerate(tv):
            ax.annotate(f"{x:.1f}", (i, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["24L", "12L", "12L+KD"])
        ax.set_title("train peak VRAM (GB)\nbatch 8, 256×256", fontsize=9, color=INK)
        ax.set_ylim(0, max(tv) * 1.18)
        style(ax, "y")
        fig.suptitle("SA-crop inference / training cost: 24L vs 12L (LoRA folded, A40, FP16 AMP, 256×256)",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, out / "05_efficiency_24l_vs_12l.png")


def write_table(rows, stem, caption):
    if not rows:
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(stem.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cols = [k for k in keys if not k.endswith("_sd")]
    lines = [f"<!-- generated by scripts/kd_ladder/plot_comparison.py -->", f"{caption}", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v, sd = r.get(c), r.get(c + "_sd")
            cells.append("—" if v is None else (f"{v} ± {sd}" if sd is not None else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("wrote", stem.with_suffix(".md").relative_to(ROOT))


if __name__ == "__main__":
    hls()
    sa_crop()
