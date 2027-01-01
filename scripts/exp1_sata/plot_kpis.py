"""
KPI graphs of Experiment 1. Re-run after any new training or evaluation; every figure is redrawn from the CSVs.

    python scripts/exp1_sata/plot_kpis.py                 # all figures the data allows; says what is still missing
    python scripts/exp1_sata/plot_kpis.py --only overview curves

Input:  results/exp1_sata/{kpis.csv, sweep.csv, stage5a_choice.json} and the training logs
Output: results/exp1_sata/figures/*.png (what each one shows: results/exp1_sata/KPI_GRAPHS.md)

  stage5a      stage5a_choice.png                      how the merge configuration was chosen (validation)
  overview     kpi_overview_<dataset>_<budget>.png     every KPI side by side, all models
  labels       score_vs_labels.png                     score against the number of training labels, 1% to 100%
  differences  paired_differences.png                  same-seed differences and the decision rule
  tradeoff     iou_vs_{latency,gflops}_<dataset>_<budget>.png   (budgets with a token sweep: 10%, 100%)
  budget       token_budget_<dataset>.png              score and boundary IoU against the tokens kept
  classes      per_class_iou_sacrop.png, iou_by_size_burn.png
  curves       training_curves_<dataset>_<budget>.png  validation score and training loss per epoch

A method added by a colleague (any token_reduction.method other than sata_merge) appears in the overview, trade-off,
class and training-curve figures by itself, under its `model` label.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

sys.path.append(str(Path(__file__).resolve().parent))
from plot_style import (AXIS, BLUE, DATASETS, GREY_LIGHT, INK, INK2, ORANGE, SCORE_NAME, SERIES, headline, plt, save)  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/exp1_sata"
FIG = OUT / "figures"
CSV_NAME = {"burn": "burn_scar", "sacrop": "sa_crop"}
SEEDS = ("42", "123", "456")
BUDGETS = ("1", "10", "25", "100")  # training labels in percent
SWEPT = ("10", "100")  # budgets whose models are also evaluated at other token budgets (Stage 6)
KEEP = 0.4375
CROPS = ["Background +\nrare crops", "Wheat", "Small grain\ngrazing", "Lucerne /\nmedics", "Planted\npastures"]
EXTRA = [("#f2a600", "v"), ("#ee7fac", "P"), ("#008a17", "X"), ("#6a4ce2", "<")]  # further methods, in order of appearance
SETTINGS = {"A": ("token", "8 12 16 20"), "B": ("token", "4 8 12 16 20"), "C": ("window", "8 12 16 20"), "D": ("window", "4 8 12 16 20")}


# ── data ─────────────────────────────────────────────────────────────────────
def read(name):
    path = OUT / name
    return list(csv.DictReader(open(path))) if path.exists() else []


def val(r, col):
    try:
        return float(r[col])
    except (KeyError, TypeError, ValueError):
        return math.nan


def chosen_config():
    f = OUT / "stage5a_choice.json"
    return json.load(open(f))["chosen"] if f.exists() else None


def series_of(r, chosen):
    """Which model a kpis.csv row belongs to: ref, main, random, noadapter, 'x:<label>' for other methods, or None."""
    red = json.loads(r["token_reduction"] or "{}")
    if r["method"] in ("", "none"):
        return "ref"
    if r["method"] != "sata_merge":
        return f"x:{r['model']}"
    if (red["mode"], r["reduce_blocks"]) != SETTINGS[chosen] or red.get("center") or abs(val(r, "keep_ratio") - KEEP) > 1e-9:
        return None
    if red["scorer"] == "random":
        return "random" if r["adapter"] == "True" else None
    return {"True": "main", "False": "noadapter"}[r["adapter"]] if red["scorer"] == "moran" else None


class Data:
    def __init__(self):
        self.chosen = chosen_config()
        self.runs = {}  # (dataset, budget, series) -> {seed: row}
        for r in read("kpis.csv"):
            ds = next((k for k, v in CSV_NAME.items() if v == r["dataset"]), None)
            s = series_of(r, self.chosen or "A")
            if ds and s:
                self.runs.setdefault((ds, r["label_pct"], s), {})[r["seed"]] = r
                if s.startswith("x:") and s not in SERIES:
                    col, mk = EXTRA[sum(k.startswith("x:") for k in SERIES) % len(EXTRA)]
                    SERIES[s] = (col, mk, s[2:])
        self.sweep = {}  # (dataset, budget, curve) -> {keep: {seed: row}}
        for r in read("sweep.csv"):
            ds = next((k for k, v in CSV_NAME.items() if v == r["dataset"]), None)
            self.sweep.setdefault((ds, r["label_pct"], r["model"]), {}).setdefault(val(r, "keep_ratio"), {})[r["seed"]] = r

    def models(self, ds, pct):
        return [s for s in SERIES if (ds, pct, s) in self.runs]

    def get(self, ds, pct, s, col):
        """Values of one KPI, one per seed that has it."""
        v = [val(r, col) for r in self.runs.get((ds, pct, s), {}).values()]
        return [x for x in v if not math.isnan(x)]


def mean(v):
    return sum(v) / len(v) if v else math.nan


def missing(name, why):
    print(f"skip  {name}: {why}")


def seeds_note(D, ds, pct, models):
    n = {len(D.runs[ds, pct, m]) for m in models}
    return f"{n.pop()} seeds" if len(n) == 1 else "seeds finished so far: " + ", ".join(
        f"{SERIES[m][2]} {len(D.runs[ds, pct, m])}" for m in models)


def model_legend(fig, models, y=0.0, x=0.01, extra=()):
    h = [Line2D([], [], color=SERIES[m][0], marker=SERIES[m][1], ls="", ms=7.5, mec="white", mew=0.8, label=SERIES[m][2]) for m in models]
    fig.legend(handles=[*h, *extra], loc="lower left", bbox_to_anchor=(x, y), ncol=len(h) + len(extra), columnspacing=1.6, handletextpad=0.4)


# ── how the configuration was chosen ─────────────────────────────────────────
def fig_stage5a(D):
    f = OUT / "stage5a_choice.json"
    if not f.exists():
        return missing("stage5a_choice.png", "stage5a_choice.json does not exist yet (select_config.py)")
    c = json.load(open(f))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, (ds, key) in zip(axes, CSV_NAME.items()):
        rows = {n: t[key] for n, t in c["configs"].items()}
        first = next(iter(rows.values()))
        limit = 100 * (first["ref_val"] - c["tolerance"])
        lo = min([limit] + [100 * r["val"] for r in rows.values()])
        hi = max([100 * first["ref_val"]] + [100 * r["val"] for r in rows.values()])
        pad = max(0.6, 0.16 * (hi - lo))
        ax.axhspan(limit, hi + 5 * pad, color="#f4f9ff", zorder=0)
        ax.axhline(limit, color=INK2, lw=1.2, dashes=(6, 4), zorder=1)
        ax.annotate(f"Limit: 24L minus 1.0 pt = {limit:.1f}", (1.0, limit), xycoords=("axes fraction", "data"), xytext=(-4, -4),
                    textcoords="offset points", ha="right", va="top", fontsize=8, color=INK2)
        ax.plot(first["ref_ms"], 100 * first["ref_val"], "D", color=INK2, ms=8, mec="white", mew=1.2, zorder=3)
        ax.annotate("24L, no merging", (first["ref_ms"], 100 * first["ref_val"]), xytext=(-9, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8.5, color=INK)
        for n, r in rows.items():
            on = n == c["chosen"]
            ax.plot(r["ms"], 100 * r["val"], "o", color=BLUE if on else "#9a9a9a", ms=10 if on else 8, mec="white", mew=1.2, zorder=4)
            mode, blocks = SETTINGS[n]
            # two points at almost the same height: the left one is labelled above, the right one below
            near = [o for k, o in rows.items() if k != n and abs(o["val"] - r["val"]) * 100 < 0.05 * (hi - lo + 2.4 * pad)]
            place = {"xytext": (9, 0), "va": "center"} if not near else (
                {"xytext": (-3, 8), "va": "bottom"} if r["ms"] < near[0]["ms"] else {"xytext": (-3, -8), "va": "top"})
            ax.annotate(f"{n}: {mode}, from block {blocks.split()[0]}" + (" (chosen)" if on else ""), (r["ms"], 100 * r["val"]),
                        textcoords="offset points", fontsize=8.5, color=INK, fontweight="bold" if on else "normal", **place)
        span = first["ref_ms"] - min(r["ms"] for r in rows.values())
        ax.set_xlim(min(r["ms"] for r in rows.values()) - 0.12 * span, first["ref_ms"] + 0.12 * span)
        ax.set_ylim(lo - 1.4 * pad, hi + pad)
        ax.grid(axis="y")
        ax.set_title(DATASETS[ds])
        ax.set_xlabel(f"Milliseconds per image (batch {4 if ds == 'burn' else 8}, bf16)   ← faster")
        ax.set_ylabel(f"Validation {SCORE_NAME[ds]} (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=2.5)
    headline(fig, f"Stage 5a: configuration {c['chosen']} is used for both datasets",
             "10% labels, seed 42, validation data only. Rule: the fastest configuration inside the shaded area on both datasets."
             if c["configs"][c["chosen"]]["qualifies"] else
             "10% labels, seed 42, validation data only. No configuration is inside the shaded area on both datasets, so the best mean score decides.")
    save(fig, FIG / "stage5a_choice.png")


# ── every KPI side by side ───────────────────────────────────────────────────
QUALITY = {
    "burn": [("test_score", "Burn IoU (%)", 100), ("test_boundary_iou", "Boundary IoU (%)", 100),
             ("test_per_image_iou", "Burn IoU, mean per image (%)", 100), ("test_recall_c1", "Burn recall (%)", 100)],
    "sacrop": [("test_score", "mIoU, 5 classes (%)", 100), ("test_crop_miou", "mIoU, 4 crop classes (%)", 100),
               ("test_boundary_iou", "Boundary IoU (%)", 100), ("test_per_image_iou", "mIoU, mean per image (%)", 100)],
}


def cost_panels(ds):
    b = 4 if ds == "burn" else 8
    return [("gflops_total", "GFLOPs per image", 1), ("ms_img_bsL_bf16", f"ms per image, batch {b}", 1),
            ("ms_img_bs1_bf16", "ms per image, batch 1", 1), ("merge_overhead_ms_img_bsL", f"of which merging, batch {b} (ms)", 1),
            ("kept_token_ratio", "Tokens processed (%)", 100), ("peak_mem_mb_bsL_bf16", f"Memory, batch {b} (GB)", 1 / 1024),
            ("train_time_s", "Training time (min)", 1 / 60), ("peak_train_vram_mb", "Training memory (GB)", 1 / 1024)]


def fig_overview(D, ds, pct):
    name = f"kpi_overview_{ds}_{int(pct):03d}.png"
    models = D.models(ds, pct)
    if len(models) < 2:
        return missing(name, "needs at least two models")
    pos = {m: len(models) - 1 - i for i, m in enumerate(models)}
    rows = [("Quality: higher is better", QUALITY[ds], "dot"), ("Speed and cost: lower is better", cost_panels(ds)[:4], "bar"),
            ("", cost_panels(ds)[4:], "bar")]
    h = 0.34 * len(models) + 0.62
    fig, axes = plt.subplots(3, 4, figsize=(12.4, 3 * h + 1.75))
    for i, (_, panels, kind) in enumerate(rows):
        for j, (col, title, f) in enumerate(panels):
            ax = axes[i, j]
            data = {m: [f * v for v in D.get(ds, pct, m, col)] for m in models}
            every = [v for vs in data.values() for v in vs]
            if not every:
                ax.set_axis_off()
                ax.set_title(f"{title}\n(not measured yet)", fontsize=9)
                continue
            if kind == "dot":
                lo, hi = min(every), max(every)
                pad = max(0.12 * (hi - lo), 0.2)
                ax.set_xlim(lo - pad, hi + pad + 0.27 * (hi - lo + 2 * pad))  # room for the column of means on the right
                if data["ref"]:
                    ax.axvline(mean(data["ref"]), color=INK2, lw=1.1, dashes=(6, 4), zorder=1)
                for m, vs in data.items():
                    c, mk, _ = SERIES[m]
                    if vs:
                        ax.plot([min(vs), max(vs)], [pos[m]] * 2, color=c, lw=1.6, alpha=0.45, zorder=2)
                        ax.plot(vs, [pos[m]] * len(vs), "o", color=c, ms=3.6, alpha=0.6, mew=0, zorder=2)
                        ax.plot(mean(vs), pos[m], mk, color=c, ms=8.5, mec="white", mew=1.3, zorder=4)
                        ax.text(1.0, pos[m], f"{mean(vs):.1f}", va="center", ha="right", fontsize=8.8, color=INK, zorder=5,
                                transform=ax.get_yaxis_transform())
            else:
                top = max(mean(v) for v in data.values() if v)
                ax.set_xlim(0, 1.24 * top if top > 0 else 1)
                for m, vs in data.items():
                    if vs:
                        v = mean(vs)
                        ax.barh(pos[m], v, height=0.56, color=SERIES[m][0], zorder=3)
                        ax.text(v + 0.02 * (top or 1), pos[m], f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                                va="center", fontsize=8.5, color=INK, zorder=5)
            ax.set_ylim(-0.6, len(models) - 0.4)
            ax.set_yticks(list(pos.values()), [SERIES[m][2] for m in models] if j == 0 else [], fontsize=8.5, color=INK)
            ax.grid(axis="x")
            ax.spines["left"].set_visible(kind == "bar")
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_title(title, fontsize=9, pad=5)
    H = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.01, 1, 1 - 0.78 / H), h_pad=3.0, w_pad=1.6)
    for i, (label, _, _) in enumerate(rows):
        if label:
            y = axes[i, 0].get_position().y1 + 0.30 / H
            fig.text(0.01, y, label, fontsize=9.5, fontweight="bold", color=INK2, va="bottom")
    headline(fig, f"KPI overview: {DATASETS[ds]}, {pct}% labels",
             f"Test set, {seeds_note(D, ds, pct, models)}. Large marker and number: mean. Small dots: single seeds. Dashed line: mean without merging. "
             "Speed: A40, bf16.", gap=0.023)
    save(fig, FIG / name)


# ── paired differences ───────────────────────────────────────────────────────
COMPARISONS = [("main", "ref", "Cost of merging\nSATA-Merge vs 24L"), ("main", "random", "Value of Moran's I\nSATA-Merge vs random"),
               ("main", "noadapter", "Value of the adapter\nwith vs without")]


def verdict(d):
    """Decision rule of the plan: a win needs all seeds and a mean of at least 0.5 pp."""
    if len(d) == 3 and all(x > 0 for x in d) and mean(d) >= 0.5:
        return "better"
    if len(d) == 3 and all(x < 0 for x in d) and mean(d) <= -0.5:
        return "worse"
    return "no detectable difference" if len(d) == 3 else f"only {len(d)} seeds so far"


def fig_differences(D):
    lines = []
    for a, b, label in COMPARISONS:
        for ds in DATASETS:
            for pct in BUDGETS:
                A, B = D.runs.get((ds, pct, a), {}), D.runs.get((ds, pct, b), {})
                both = [s for s in SEEDS if s in A and s in B]
                if both:
                    lines.append((label, f"{DATASETS[ds]}, {pct}%", {c: [100 * (val(A[s], c) - val(B[s], c)) for s in both]
                                                                    for c in ("test_score", "test_boundary_iou")}))
    if not lines:
        return missing("paired_differences.png", "no pair of models with a common seed yet")
    ys, y, heads, last = [], 0.0, [], None
    for label, *_ in lines:
        if last is not None and label != last:
            y -= 0.9
        if label != last:
            heads.append((y, label))
        ys.append(y)
        y -= 1.0
        last = label
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 0.42 * (ys[0] - ys[-1]) + 2.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, col, title in zip(axes, ("test_score", "test_boundary_iou"), ("Main score (burn IoU or 5-class mIoU)", "Boundary IoU")):
        # 1% labels are too noisy to set the scale: what lies outside is drawn as an arrow at the edge, with its value
        allv = [v for _, name, d in lines for v in d[col] if not name.endswith(", 1%")] or [v for *_, d in lines for v in d[col]]
        lim = max(1.0, 1.15 * max(map(abs, allv)))
        ax.axvspan(-0.5, 0.5, color=GREY_LIGHT, zorder=0)
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        for yy, (_, name, d) in zip(ys, lines):
            v = d[col]
            ax.plot([max(min(v), -lim), min(max(v), lim)], [yy, yy], color=BLUE, lw=1.6, alpha=0.4, zorder=2)
            ax.plot([x for x in v if abs(x) < lim], [yy] * sum(abs(x) < lim for x in v), "o", color=BLUE, ms=4.5, alpha=0.65, mew=0, zorder=3)
            if abs(mean(v)) < lim:
                ax.plot(mean(v), yy, "D", color=BLUE, ms=8, mec="white", mew=1.3, zorder=4)
            for x in (x for x in v if abs(x) >= lim):
                ax.plot(math.copysign(0.97 * lim, x), yy, ">" if x > 0 else "<", color=BLUE, ms=8, mec="white", mew=1, zorder=4)
                ax.annotate(f"one seed {x:+.1f}", (math.copysign(0.97 * lim, x), yy), xytext=(0, 7), textcoords="offset points",
                            ha="right" if x > 0 else "left", fontsize=7.5, color=INK2)
            ax.text(1.02, yy, f"{mean(v):+.1f} pp, {sum(x > 0 for x in v)}/{len(v)} up: {verdict(v)}", va="center", fontsize=8.3,
                    color=INK, transform=ax.get_yaxis_transform(), fontweight="bold" if verdict(v) in ("better", "worse") else "normal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
        ax.set_yticks(ys, [n for _, n, _ in lines] if ax is axes[0] else [], fontsize=8.5, color=INK)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Percentage points (right: better)")
    fig.tight_layout(rect=(0.13, 0, 1, 1 - 0.75 / fig.get_figheight()), w_pad=1.0)
    for yy, label in heads:
        axes[0].annotate(label, (0, yy), xycoords=("figure fraction", "data"), xytext=(6, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=8.8, fontweight="bold", color=INK, annotation_clip=False)
    headline(fig, "Same-seed differences: is the change real?",
             "Diamond: mean. Dots: seeds. Grey band: ±0.5 pp. A change counts only if all 3 seeds agree and the mean lies outside the band.")
    save(fig, FIG / "paired_differences.png")


# ── accuracy against latency / GFLOPs, and against the token budget ──────────
CURVES = [("trained moran", BLUE, True, "Moran's I, trained with merging"), ("trained random", ORANGE, True, "Random, trained with merging"),
          ("post-hoc moran", BLUE, False, "Moran's I, added to plain 24L"), ("post-hoc random", ORANGE, False, "Random, added to plain 24L")]


def curve(D, ds, pct, name, xcol, ycol):
    pts = []
    for keep, by_seed in sorted(D.sweep.get((ds, pct, name), {}).items(), reverse=True):
        x, y = mean([val(r, xcol) for r in by_seed.values()]), mean([val(r, ycol) for r in by_seed.values()])
        if not (math.isnan(x) or math.isnan(y)):
            pts.append((keep, x, y))
    return pts


def draw_curves(ax, D, ds, pct, xcol, ycol, fx=1.0, label_keep=True):
    seen = []
    for name, col, trained, _ in CURVES:
        p = curve(D, ds, pct, name, xcol, ycol)
        if len(p) < 2:
            continue
        seen.append(name)
        x, y = [fx * q[1] for q in p], [100 * q[2] for q in p]
        ax.plot(x, y, color=col, lw=2.0 if trained else 1.3, marker="o", ms=5.5 if trained else 5, mec="white" if trained else col,
                mew=0.9 if trained else 1.1, mfc=col if trained else "white", zorder=4 if trained else 3)
        if label_keep and name == "trained moran":
            below = (ds, pct, "trained random") in D.sweep  # that curve runs just above this one
            for (k, _, _), xx, yy in zip(p, x, y):
                big = abs(k - KEEP) < 1e-9  # drawn under the large marker of the trained model
                close = {1.0: -10, 0.75: 10}.get(k, 0) if abs(x[0] - x[1]) < 0.06 * (max(x) - min(x)) else 0  # 75% saves almost no time
                t = ax.annotate("44%" if big else f"{k:.0%}", (xx, yy), xytext=(close, (-1 if below else 1) * (11 if big else 7)),
                                textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=7.8, color=INK, zorder=8)
                t.set_path_effects([withStroke(linewidth=2.5, foreground="white")])
    return seen


def curve_handles(seen):
    return [Line2D([], [], color=c, lw=2.0 if t else 1.3, marker="o", ms=5.5, mfc=c if t else "white", mec="white" if t else c, label=lab)
            for n, c, t, lab in CURVES if n in seen]


def fig_tradeoff(D, ds, pct, xcol, xname, stem):
    name = f"iou_vs_{stem}_{ds}_{int(pct):03d}.png"
    models = [m for m in D.models(ds, pct) if D.get(ds, pct, m, xcol)]
    if len(models) < 2:
        return missing(name, "needs at least two models with timings")
    fig, ax = plt.subplots(figsize=(7.6, 5.7))
    seen = draw_curves(ax, D, ds, pct, xcol, "test_score")
    ref = 100 * mean(D.get(ds, pct, "ref", "test_score"))
    ax.axhline(ref, color=INK2, lw=1.1, dashes=(6, 4), zorder=1)
    for m in models:
        c, mk, lab = SERIES[m]
        x, ys = mean(D.get(ds, pct, m, xcol)), [100 * v for v in D.get(ds, pct, m, "test_score")]
        ax.plot([x, x], [min(ys), max(ys)], color=c, lw=1.6, alpha=0.45, zorder=5)
        ax.plot(x, mean(ys), mk, color=c, ms=11, mec="white", mew=1.6, zorder=7)
    ax.margins(x=0.07, y=0.08)
    ax.set_xlabel(f"{xname}   ← cheaper")
    ax.set_ylabel(f"Test {SCORE_NAME[ds]} (%)")
    ax.grid(axis="both")
    h = [Line2D([], [], color=SERIES[m][0], marker=SERIES[m][1], ls="", ms=8.5, mec="white", mew=1, label=SERIES[m][2]) for m in models]
    fig.tight_layout(rect=(0, 0.125, 1, 0.895))
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.13), ncol=1 if seen else len(h), fontsize=8.2, labelspacing=0.35)
    if seen:
        fig.legend(handles=curve_handles(seen), loc="upper left", bbox_to_anchor=(0.42, 0.13), ncol=1, fontsize=8.2, labelspacing=0.35)
    headline(fig, f"Accuracy against {'speed' if stem == 'latency' else 'compute'}: {DATASETS[ds]}, {pct}% labels",
             "Up and to the left is better. Large markers: trained models, with the range of the seeds. Dashed: no merging."
             + ("\nCurves: the same models with 100% to 25% of the tokens kept at inference." if seen else ""))
    save(fig, FIG / name)


def fig_budget(D, ds):
    name = f"token_budget_{ds}.png"
    pcts = [p for p in SWEPT if any((ds, p, c[0]) in D.sweep for c in CURVES)]
    if not pcts:
        return missing(name, "sweep.csv has no rows for this dataset yet")
    fig, axes = plt.subplots(2, len(pcts), figsize=(5.4 * len(pcts), 7.0), squeeze=False, sharex=True)
    seen = set()
    for j, pct in enumerate(pcts):
        for i, (col, lab) in enumerate((("test_score", SCORE_NAME[ds]), ("test_boundary_iou", "Boundary IoU"))):
            ax = axes[i, j]
            seen |= set(draw_curves(ax, D, ds, pct, "keep_ratio", col, fx=100, label_keep=False))
            r = D.get(ds, pct, "ref", col)
            if r:
                ax.axhline(100 * mean(r), color=INK2, lw=1.1, dashes=(6, 4), zorder=1)
            ax.set_xticks([25, 33, 43.75, 60, 75, 100], ["25", "33", "44", "60", "75", "100"])
            ax.grid(axis="y")
            ax.set_ylabel(f"Test {lab} (%)")
            if i == 0:
                ax.set_title(f"{pct}% labels")
            else:
                ax.set_xlabel("Patch tokens kept in the merged blocks (%)")
    fig.tight_layout(rect=(0, 0.045, 1, 0.915), h_pad=1.6, w_pad=2.0)
    fig.legend(handles=curve_handles(seen) + [Line2D([], [], color=INK2, lw=1.1, dashes=(6, 4), label="24L, no merging")],
               loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, columnspacing=1.6, fontsize=8.3)
    headline(fig, f"How far can the tokens be cut? {DATASETS[ds]}",
             "Mean of 3 seeds, no retraining: only the number of kept tokens changes. Models trained with merging were trained at 44%.")
    save(fig, FIG / name)


# ── accuracy against the number of labels ────────────────────────────────────
def n_train(ds, pct):
    root = ROOT / "data/splits" / ("" if ds == "burn" else "sa_crop")
    return json.load(open(root / "seed_42" / f"split_{int(pct):03d}pct.json"))["n_scenes"]


def fig_labels(D):
    name = "score_vs_labels.png"
    have = {ds: [p for p in BUDGETS if (ds, p, "ref") in D.runs and (ds, p, "main") in D.runs] for ds in DATASETS}
    if min(map(len, have.values())) < 2:
        return missing(name, "needs both models at two or more label budgets on both datasets")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    for j, ds in enumerate(DATASETS):
        x = {p: math.log10(float(p)) for p in have[ds]}
        for i, (col, lab) in enumerate((("test_score", SCORE_NAME[ds]), ("test_boundary_iou", "Boundary IoU"))):
            ax = axes[i, j]
            v = {(p, m): [100 * y for y in D.get(ds, p, m, col)] for p in x for m in ("ref", "main")}
            lo, hi = min(map(min, v.values())), max(map(max, v.values()))
            ax.set_ylim(lo - 0.13 * (hi - lo), hi + 0.30 * (hi - lo))
            ax.set_xlim(min(x.values()) - 0.62, 2.17)
            ax.add_patch(plt.Rectangle((0, 0.9), 1, 0.1, transform=ax.transAxes, color=GREY_LIGHT, lw=0, zorder=0))
            ax.text(0.012, 0.95, "Difference", transform=ax.transAxes, va="center", fontsize=8.3, color=INK2)
            for m, dx in (("ref", -0.018), ("main", 0.018)):
                c, mk, _ = SERIES[m]
                ax.plot([x[p] + dx for p in x], [mean(v[p, m]) for p in x], color=c, lw=2, zorder=3)
                for p in x:
                    other = "main" if m == "ref" else "ref"
                    ax.plot([x[p] + dx] * 2, [min(v[p, m]), max(v[p, m])], color=c, lw=1.8, alpha=0.4, zorder=2)
                    ax.plot(x[p] + dx, mean(v[p, m]), mk, color=c, ms=8.5, mec="white", mew=1.3, zorder=4)
                    up = mean(v[p, m]) >= mean(v[p, other])
                    ax.annotate(f"{mean(v[p, m]):.1f}", (x[p] + dx, (max if up else min)(v[p, "ref"] + v[p, "main"])), xytext=(0, 5 if up else -5),
                                textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=8.3, color=INK)
            for p in x:
                A, B = D.runs[ds, p, "main"], D.runs[ds, p, "ref"]
                d = [100 * (val(A[s], col) - val(B[s], col)) for s in SEEDS if s in A and s in B]
                if d:
                    ax.text(x[p], 0.95, f"{mean(d):+.1f} pp", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8.8,
                            color=INK, fontweight="bold" if verdict(d) in ("better", "worse") else "normal")
            ax.set_xticks(list(x.values()), [f"{p}%\n{n_train(ds, p):,} images" for p in x])
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(plt.MaxNLocator(6))
            ax.set_ylabel(f"Test {lab} (%)")
            if i == 0:
                ax.set_title(DATASETS[ds], pad=8)
            else:
                ax.set_xlabel("Share of the training labels (log scale)")
    fig.tight_layout(rect=(0, 0.045, 1, 0.915), h_pad=1.8, w_pad=2.4)
    model_legend(fig, ["ref", "main"])
    headline(fig, "Does merging still work with few labels?",
             "Markers and numbers: mean of 3 seeds; thin vertical lines: range of the seeds. Grey strip: SATA-Merge minus 24L with the same seeds, "
             "bold if it counts\nby the decision rule (all 3 seeds agree and at least 0.5 pp).")
    save(fig, FIG / name)


# ── classes and object sizes ─────────────────────────────────────────────────
def grouped_dots(D, ds, name, cols, labels, title, subtitle):
    pcts = [p for p in BUDGETS if len(D.models(ds, p)) >= 2]
    if not pcts:
        return missing(name, "needs at least two models")
    ncol, nrow = min(2, len(pcts)), math.ceil(len(pcts) / 2)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, nrow * (0.82 * len(cols) + 0.75) + 1.15), sharex=True, squeeze=False)
    for ax in axes.flat[len(pcts):]:
        ax.set_axis_off()
    shown = [m for m in SERIES if any(m in D.models(ds, p) for p in pcts)]
    for at, (ax, pct) in enumerate(zip(axes.flat, pcts)):
        models = D.models(ds, pct)
        step = min(0.24, 0.72 / max(1, len(models) - 1))
        top = step * (len(models) - 1) / 2
        for i, col in enumerate(cols):
            y0 = len(cols) - 1 - i
            if i:
                ax.axhline(y0 + 0.5, color=AXIS, lw=0.5)
            for k, m in enumerate(models):
                vs = [100 * v for v in D.get(ds, pct, m, col)]
                if vs:
                    y, (c, mk, _) = y0 + top - k * step, SERIES[m]
                    ax.plot([min(vs), max(vs)], [y, y], color=c, lw=1.6, alpha=0.45, zorder=2)
                    ax.plot(mean(vs), y, mk, color=c, ms=7.5, mec="white", mew=1.1, zorder=3)
                    ax.annotate(f"{mean(vs):.1f}", (max(vs), y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.8, color=INK)
        ax.set_yticks(range(len(cols)), labels[::-1] if at % ncol == 0 else [], fontsize=9, color=INK)
        ax.set_ylim(-0.5, len(cols) - 0.5)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{pct}% labels")
        if at + ncol >= len(pcts):
            ax.set_xlabel("Test IoU (%)")
    every = [100 * v for p in pcts for m in D.models(ds, p) for col in cols for v in D.get(ds, p, m, col)]
    axes[0, 0].set_xlim(-0.02 * max(every), 1.12 * max(every))  # shared by both panels; room for the last label
    H = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.34 / H, 1, 1 - 0.72 / H), w_pad=1.5, h_pad=1.6)
    model_legend(fig, shown)
    headline(fig, title, subtitle)
    save(fig, FIG / name)


def fig_classes(D):
    grouped_dots(D, "sacrop", "per_class_iou_sacrop.png", [f"test_iou_c{c}" for c in range(5)], CROPS, "IoU per crop class: SA-crop-type",
                 "Marker and number: mean over seeds. Line: range of the seeds.")
    sizes = [("small", "Small scars\n(< 1,000 px)"), ("medium", "Medium scars\n(1,000–10,000 px)"), ("large", "Large scars\n(> 10,000 px)")]
    n = {}
    any_run = next(iter(D.runs.get(("burn", "10", "ref"), {}).values()), None)
    if any_run and (OUT / "evals" / f"{any_run['run_id']}.json").exists():
        m = json.load(open(OUT / "evals" / f"{any_run['run_id']}.json"))["test"]["metrics"]
        n = {k: int(m[f"n_scars_{k}"]) for k, _ in sizes}
    grouped_dots(D, "burn", "iou_by_size_burn.png", [f"test_iou_{k}" for k, _ in sizes],
                 [lab + (f"\nn = {n[k]}" if n else "") for k, lab in sizes], "IoU by scar size: HLS Burn Scars",
                 "Marker and number: mean over seeds. Line: range of the seeds. n: burn scars in the test set.")


# ── training curves ──────────────────────────────────────────────────────────
def log_of(row):
    run = row["run_id"].split("@")[0]
    for base in (OUT / "logs", ROOT / "results/logs"):
        v = sorted((base / run).glob("version_*/metrics.csv"), key=lambda p: int(p.parent.name.split("_")[1]))
        if v:
            return list(csv.DictReader(open(v[-1])))
    return []


def fig_curves(D, ds, pct):
    name = f"training_curves_{ds}_{int(pct):03d}.png"
    models = D.models(ds, pct)
    if len(models) < 2:
        return missing(name, "needs at least two models")
    key = "val/burn_iou_pooled" if ds == "burn" else "val/mean_iou_pooled"
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.4), sharex="col", sharey="row", gridspec_kw={"height_ratios": [1.5, 1]})
    best_all = []
    for j, seed in enumerate(SEEDS):
        for m in models:
            row = D.runs[ds, pct, m].get(seed)
            log = log_of(row) if row else []
            if not log:
                continue
            c, mk, _ = SERIES[m]
            z = 5 if m == "main" else 3
            v = [(int(float(r["epoch"])), 100 * float(r[key])) for r in log if r.get(key)][:-2]  # last two: final val and test
            t = [(int(float(r["epoch"])), float(r["train/loss_epoch"])) for r in log if r.get("train/loss_epoch")]
            axes[0, j].plot(*zip(*v), color=c, lw=1.4, alpha=0.9, zorder=z)
            b = int(row["best_epoch"])
            top = dict(v)[b]
            best_all.append(top)
            axes[0, j].plot(b, top, mk, color=c, ms=9, mec="white", mew=1.4, zorder=z + 5)
            axes[1, j].plot(*zip(*t), color=c, lw=1.4, alpha=0.9, zorder=z)
        axes[0, j].set_title(f"Seed {seed}")
        axes[1, j].set_xlabel("Epoch")
        for ax in axes[:, j]:
            ax.grid(axis="y")
    if not best_all:
        plt.close(fig)
        return missing(name, "no training logs found")
    lo = np.percentile([y for ax in axes[0] for ln in ax.lines for y in ln.get_ydata()], 4)
    axes[0, 0].set_ylim(lo - 2, max(best_all) + 2)
    axes[0, 0].set_ylabel(f"Validation {SCORE_NAME[ds]} (%)")
    axes[1, 0].set_ylabel("Training loss")
    axes[1, 0].set_ylim(bottom=0)
    fig.tight_layout(rect=(0, 0.045, 1, 0.905), h_pad=1.2, w_pad=1.2)
    model_legend(fig, models)
    headline(fig, f"Training curves: {DATASETS[ds]}, {pct}% labels",
             "Marker: the epoch that was kept (best validation score). Training stops 30 epochs after it, or at epoch 100.")
    save(fig, FIG / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = ["stage5a", "overview", "labels", "differences", "tradeoff", "budget", "classes", "curves"]
    ap.add_argument("--only", nargs="*", choices=groups, default=groups)
    args = ap.parse_args()
    D = Data()
    todo = set(args.only)
    if "stage5a" in todo:
        fig_stage5a(D)
    if "labels" in todo:
        fig_labels(D)
    if "differences" in todo:
        fig_differences(D)
    if "classes" in todo:
        fig_classes(D)
    for ds in DATASETS:
        if "budget" in todo:
            fig_budget(D, ds)
        for pct in BUDGETS:
            if "overview" in todo:
                fig_overview(D, ds, pct)
            if "tradeoff" in todo and pct in SWEPT:
                fig_tradeoff(D, ds, pct, "ms_img_bsL_bf16", f"Milliseconds per image (A40, batch {4 if ds == 'burn' else 8}, bf16)", "latency")
                fig_tradeoff(D, ds, pct, "gflops_total", "GFLOPs per image (forward pass)", "gflops")
            if "curves" in todo:
                fig_curves(D, ds, pct)


if __name__ == "__main__":
    main()
