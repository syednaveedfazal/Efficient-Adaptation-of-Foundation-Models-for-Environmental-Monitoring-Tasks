"""
scripts/depth_merge/analyze.py — aggregate results/depth_merge/all_runs.csv, apply the
selection rules (val only), and draw the study's plots.

    python scripts/depth_merge/analyze.py stage1   # k* + depth_curve.png
    python scripts/depth_merge/analyze.py stage2   # merge schedule choice
    python scripts/depth_merge/analyze.py report   # per-budget tables, label_scaling, iou_vs_latency, paired tests

Selection uses val_burn_iou_pooled only; test numbers are reported, never used to choose.
"""

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results/depth_merge")
CSV = OUT / "all_runs.csv"
LAT = OUT / "latency_a40.json"
SEEDS = (42, 123, 456)
BUDGETS = (1, 10, 25, 50, 100)
TOL = 0.01  # 1.0 IoU point

# Reference categorical palette (light), fixed slot order — colour follows the model, never its rank.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def arch_of(row) -> str:
    cfg = row["config"]
    if cfg == "kd_teacher_lora_r8":
        return "24l_lora_r8"
    if cfg == "kd_s3_first12_nokd":
        return "firstk12"
    name = cfg[3:] if cfg.startswith("dm_") else cfg
    # `late` on k <= 8 merges nothing: same architecture as unmerged first-k
    if name.endswith("_late") and name.startswith("firstk") and int(name[6:].split("_")[0]) <= 8:
        name = name.split("_")[0]
    return name


def load_rows():
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["arch"] = arch_of(r)
        r["label_pct"] = int(r["label_pct"]); r["seed"] = int(r["seed"]); r["k"] = int(r["k"])
        for key, v in list(r.items()):
            if key.startswith(("val_", "test_")):
                r[key] = float(v) if v not in ("", "nan") else float("nan")
    return rows


def latency():
    return json.load(open(LAT))["archs"] if LAT.exists() else {}


def ms(lat, arch, key="bs4_bf16"):
    return lat.get(arch, {}).get(key, {}).get("ms_per_img", float("nan"))


def group(rows):
    g = defaultdict(dict)  # (arch, budget) -> seed -> row
    for r in rows:
        g[(r["arch"], r["label_pct"])][r["seed"]] = r
    return g


def agg(seed_rows, metric):
    vals = [r[metric] for _, r in sorted(seed_rows.items()) if not math.isnan(r[metric])]
    if not vals:
        return float("nan"), float("nan"), 0
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0), len(vals)


def fmt(m, s, n=None):
    if math.isnan(m):
        return "—"
    return f"{m:.4f} ± {s:.4f}" + (f" (n={n})" if n is not None and n != 3 else "")


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.label.set_color(TEXT); ax.xaxis.label.set_color(TEXT)


# ── paired t-test over seeds (no scipy): two-sided p from the t distribution ──
def _t_cdf(t, df):
    # P(T <= t) via regularized incomplete beta, computed by continued fraction (Numerical Recipes betacf)
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5

    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-30 else 1e-30); h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            de = d * c; h *= de
            if abs(de - 1) < 1e-12:
                break
        return h

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) if 0 < x < 1 else 0.0
    ibeta = front * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * betacf(b, a, 1 - x) / b
    return 1 - 0.5 * ibeta if t > 0 else 0.5 * ibeta


def paired(a_rows, b_rows, metric="test_burn_iou_pooled"):
    seeds = sorted(set(a_rows) & set(b_rows))
    d = [a_rows[s][metric] - b_rows[s][metric] for s in seeds]
    if len(d) < 2:
        return None
    md, sd = st.mean(d), st.stdev(d)
    if sd == 0:
        return md, sd, float("inf"), 0.0, len(d), d
    t = md / (sd / math.sqrt(len(d)))
    p = 2 * (1 - _t_cdf(abs(t), len(d) - 1))
    return md, sd, t, p, len(d), d


# ── Stage 1 ──
def stage1():
    rows, lat = load_rows(), latency()
    g = group(rows)
    ks = (6, 8, 10, 12, 16)
    lines = ["## Stage 1 — depth sweep (selection on val, pooled burn IoU)\n",
             "| Model | ms/img BS4 bf16 | val 10% | val 100% | test 10% | test 100% |", "| --- | --- | --- | --- | --- | --- |"]
    ref = {b: agg(g.get(("24l_lora_r8", b), {}), "val_burn_iou_pooled")[0] for b in (10, 100)}
    for arch, label in [(f"firstk{k}", f"First-{k}") for k in ks] + [("24l_lora_r8", "24L LoRA r8")]:
        cells = [fmt(*agg(g.get((arch, b), {}), f"{p}_burn_iou_pooled")) for p in ("val", "test") for b in (10, 100)]
        lines.append(f"| {label} | {ms(lat, arch):.2f} | " + " | ".join(cells) + " |")
    qual = []
    for k in ks:
        ok = all(
            len(g.get((f"firstk{k}", b), {})) == 3
            and agg(g[(f"firstk{k}", b)], "val_burn_iou_pooled")[0] >= ref[b] - TOL
            for b in (10, 100)
        )
        qual.append((k, ok))
    complete = all(len(g.get((f"firstk{k}", b), {})) == 3 for k in ks for b in (10, 100)) and \
        all(len(g.get(("24l_lora_r8", b), {})) == 3 for b in (10, 100))
    below12 = [k for k, ok in qual if ok and k < 12]
    kstar = min(below12) if below12 else 12
    lines.append(f"\n24L val reference: 10% {ref[10]:.4f}, 100% {ref[100]:.4f}; rule: mean val ≥ ref − 0.010 at both.")
    lines.append("Qualifies: " + ", ".join(f"k={k}: {'yes' if ok else 'no'}" for k, ok in qual))
    lines.append(f"**k\\* = {kstar}**" + ("" if complete else "  (INCOMPLETE — not all runs finished)"))
    print("\n".join(lines))
    json.dump({"kstar": kstar, "complete": complete, "qualifies": dict(qual)}, open(OUT / "stage1_choice.json", "w"), indent=2)
    depth_curve(g, lat, ks)
    return kstar


def depth_curve(g, lat, ks):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    xs = list(ks) + [24]
    for i, b in enumerate((10, 100)):
        pts = []
        for k in xs:
            arch = "24l_lora_r8" if k == 24 else f"firstk{k}"
            m, s, n = agg(g.get((arch, b), {}), "test_burn_iou_pooled")
            if n:
                pts.append((k, m, s))
        if not pts:
            continue
        x, y, e = zip(*pts)
        ax.errorbar(x, y, yerr=e, color=SLOTS[i], linewidth=2, marker="o", markersize=6, capsize=3,
                    label=f"{b}% labels")
        ax.annotate(f"{b}%", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", color=TEXT, fontsize=9, va="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k}{'*' if k == 24 else ''}\n{ms(lat, '24l_lora_r8' if k == 24 else f'firstk{k}'):.1f} ms" for k in xs])
    ax.set_xlabel("Encoder blocks k (24* = 24L LoRA r8 reference)  /  latency, BS 4 bf16, A40")
    ax.set_ylabel("Test burn IoU (pooled), mean ± std over 3 seeds")
    ax.set_title("Depth sweep: first-k Prithvi-300M blocks", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "depth_curve.png")
    plt.close(fig)


# ── Stage 2 ──
def stage2():
    rows, lat = load_rows(), latency()
    kstar = json.load(open(OUT / "stage1_choice.json"))["kstar"]
    by = {(r["arch"], r["label_pct"], r["seed"]): r for r in rows}
    base = by.get((f"firstk{kstar}", 10, 42))
    lines = [f"## Stage 2 — merge schedule on First-{kstar} (10%, seed 42; selection on val)\n",
             "| Schedule | merged blocks | ms/img BS4 bf16 | val pooled | Δ vs unmerged | qualifies |", "| --- | --- | --- | --- | --- | --- |"]
    from src.models.depth_merge import merge_plan  # noqa
    cands = []
    lines.append(f"| none | — | {ms(lat, f'firstk{kstar}'):.2f} | {base['val_burn_iou_pooled']:.4f} | — | (reference) |")
    for sched in ("late", "mid", "dense"):
        plan = merge_plan(kstar, sched)
        arch = f"firstk{kstar}_{sched}" if plan else f"firstk{kstar}"
        r = by.get((f"firstk{kstar}_{sched}" if plan else None, 10, 42)) if plan else None
        if plan is None:
            lines.append(f"| {sched} | none (start ≥ k) | — | — | — | no merging |")
            continue
        if r is None:
            lines.append(f"| {sched} | {plan[0]}–{kstar - 1} | {ms(lat, arch):.2f} | pending | | |")
            continue
        d = r["val_burn_iou_pooled"] - base["val_burn_iou_pooled"]
        ok = d >= -TOL
        cands.append((ms(lat, arch), sched, ok))
        lines.append(f"| {sched} | {plan[0]}–{kstar - 1} | {ms(lat, arch):.2f} | {r['val_burn_iou_pooled']:.4f} | {d:+.4f} | {'yes' if ok else 'no'} |")
    passing = sorted(c for c in cands if c[2])
    choice = passing[0][1] if passing else None
    lines.append(f"\n**Chosen schedule: {choice or 'none qualifies — merging skipped in Stage 3'}**")
    print("\n".join(lines))
    json.dump({"kstar": kstar, "schedule": choice}, open(OUT / "stage2_choice.json", "w"), indent=2)


# ── Report ──
REPORT_MODELS = None


def report_models():
    s1 = json.load(open(OUT / "stage1_choice.json"))
    s2 = json.load(open(OUT / "stage2_choice.json"))
    k, sch = s1["kstar"], s2["schedule"]
    models = [("24l_lora_r8", "24L LoRA r8"), ("24l_exp1b", "24L + Exp 1B merge"), ("firstk12", "First-12")]
    if k != 12:
        models.append((f"firstk{k}", f"First-{k}"))
    if sch:
        models.append((f"firstk{k}_{sch}", f"First-{k} + {sch} merge (main)"))
    models.append(("p100m_lora_r8", "Prithvi-100M-TL LoRA r8"))
    return models, k, sch


def report():
    rows, lat = load_rows(), latency()
    g = group(rows)
    models, kstar, sch = report_models()
    color = {a: SLOTS[i] for i, (a, _) in enumerate(models)}
    main = f"firstk{kstar}_{sch}" if sch else f"firstk{kstar}"
    out = []
    for b in BUDGETS:
        out.append(f"\n### {b}% labels\n")
        out.append("| Model | test burn IoU | per-image | boundary | recall | small | medium | large | GFLOPs | ms BS1 fp32 | ms BS1 bf16 | ms BS4 fp32 | ms BS4 bf16 | img/s BS4 bf16 | train VRAM MB | trainable params |")
        out.append("| " + " | ".join(["---"] * 16) + " |")
        ranked = sorted(models, key=lambda m: -agg(g.get((m[0], b), {}), "test_burn_iou_pooled")[0]
                        if agg(g.get((m[0], b), {}), "test_burn_iou_pooled")[2] else 1)
        for arch, label in ranked:
            sr = g.get((arch, b), {})
            if not sr:
                out.append(f"| {label} | not run | " + " | ".join([""] * 14) + " |"); continue
            cell = lambda m: f"{agg(sr, m)[0]:.4f}" if agg(sr, m)[2] else "—"  # noqa: E731
            L = lat.get(arch, {})
            vram = st.mean(float(r["peak_train_vram_mb"]) for r in sr.values() if r["peak_train_vram_mb"])
            out.append(
                f"| {label} | {fmt(*agg(sr, 'test_burn_iou_pooled'))} | {cell('test_burn_iou_per_image')} | "
                f"{cell('test_boundary_iou')} | {cell('test_burn_recall')} | {cell('test_iou_small')} | {cell('test_iou_medium')} | "
                f"{cell('test_iou_large')} | {L.get('gflops_fwd', float('nan')):.0f} | {ms(lat, arch, 'bs1_fp32'):.2f} | "
                f"{ms(lat, arch, 'bs1_bf16'):.2f} | {ms(lat, arch, 'bs4_fp32'):.2f} | {ms(lat, arch, 'bs4_bf16'):.2f} | "
                f"{L.get('bs4_bf16', {}).get('img_per_s', float('nan')):.0f} | {vram:.0f} | {L.get('params_trainable', 0) / 1e6:.2f}M |")
    out.append("\n### Paired comparison over seeds (test pooled burn IoU, main model − other)\n")
    out.append("| Budget | vs | mean Δ | std Δ | t | p (two-sided) | per-seed Δ | within seed noise? |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for b in BUDGETS:
        for other, olabel in (("24l_lora_r8", "24L LoRA r8"), ("p100m_lora_r8", "Prithvi-100M")):
            res = paired(g.get((main, b), {}), g.get((other, b), {}))
            if res is None:
                continue
            md, sd, t, p, n, d = res
            noise = st.mean(agg(g[(x, b)], "test_burn_iou_pooled")[1] for x in (main, other))
            verdict = "yes" if (p > 0.05 and abs(md) <= max(noise, 0.005)) else ("no (p<0.05)" if p <= 0.05 else "unclear (p>0.05, |Δ| > seed std)")
            out.append(f"| {b}% | {olabel} | {md:+.4f} | {sd:.4f} | {t:+.2f} | {p:.3f} | {', '.join(f'{x:+.3f}' for x in d)} | {verdict} |")
    Path(OUT / "report_tables.md").write_text("\n".join(out))
    print("\n".join(out))
    label_scaling(g, models, color)
    for b in (10, 100):
        iou_vs_latency(g, lat, models, color, b)


def label_scaling(g, models, color):
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=150)
    for arch, label in models:
        pts = [(b, *agg(g.get((arch, b), {}), "test_burn_iou_pooled")[:2]) for b in BUDGETS if g.get((arch, b))]
        if not pts:
            continue
        x, y, e = zip(*pts)
        ax.errorbar(x, y, yerr=e, color=color[arch], linewidth=2, marker="o", markersize=5, capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS); ax.set_xticklabels([f"{b}%" for b in BUDGETS])
    ax.set_xlabel("Label budget (share of 540 training scenes, log scale)")
    ax.set_ylabel("Test burn IoU (pooled), mean ± std over seeds")
    ax.set_title("Label scaling", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout(); fig.savefig(OUT / "label_scaling.png"); plt.close(fig)


def iou_vs_latency(g, lat, models, color, b):
    fig, ax = plt.subplots(figsize=(9.4, 4.6), dpi=150)
    placed = []  # (x, y) of labels already drawn, to push near-colliding labels below their point
    pts = []
    for arch, label in models:
        m, s, n = agg(g.get((arch, b), {}), "test_burn_iou_pooled")
        if n:
            pts.append((ms(lat, arch), m, s, arch, label))
    yr = (max(p[1] for p in pts) - min(p[1] for p in pts)) or 0.01
    for x, m, s, arch, label in sorted(pts):
        ax.errorbar([x], [m], yerr=[s], color=color[arch], marker="o", markersize=8, capsize=3, linewidth=2,
                    markeredgecolor="white", markeredgewidth=2, label=label)
        clash = any(abs(x - px) < 1.5 and abs(m - py) < 0.12 * yr for px, py in placed)
        ax.annotate(label, (x, m), xytext=(7, -12 if clash else 4), textcoords="offset points", fontsize=8, color=TEXT)
        placed.append((x, m))
    ax.set_xlabel("Latency, ms/img (A40, BS 4, bf16, LoRA folded)")
    ax.set_ylabel("Test burn IoU (pooled), mean ± std")
    ax.set_title(f"Accuracy vs latency — {b}% labels", color=TEXT, fontsize=11, loc="left")
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)
    fig.tight_layout(); fig.savefig(OUT / f"iou_vs_latency_{b:03d}.png"); plt.close(fig)


if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    {"stage1": stage1, "stage2": stage2, "report": report}[sys.argv[1]]()
