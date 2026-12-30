"""
Compare the re-evaluated (reused) checkpoints in kpis.csv with the numbers reported when they were trained.

    python scripts/exp1_sata/check_reproduction.py [--tol 0.003] [--markdown]

Earlier values come from the first of: results/<study>/evals/<run>.json (the study's own re-evaluation),
results/metrics/<run>.json (written by train.py right after training).
Exit code 1 if a run, or a 10% mean named in the plan, is further away than the tolerance.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = {("burn_scar", "24L LoRA r8"): 0.792, ("burn_scar", "24L + SATA-Merge A"): 0.781,
        ("sa_crop", "24L LoRA r8"): 0.3535}


def earlier(run, dataset):
    """[(source, val, test), ...] for every earlier evaluation of this checkpoint that is on disk."""
    out = []
    f = ROOT / "results/depth_merge/evals" / f"{run}.json"
    if f.exists():
        r = json.loads(f.read_text())["row"]
        out.append(("depth_merge/evals", r["val_burn_iou_pooled"], r["test_burn_iou_pooled"]))
    f = ROOT / "results/metrics" / f"{run}.json"
    if f.exists():
        r = json.loads(f.read_text())
        key = "burn_iou_pooled" if dataset == "burn_scar" else next(
            k for k in ("miou_pooled", "mean_iou_pooled", "miou") if k in r["test_metrics"])
        out.append(("metrics", r["metrics"][key], r["test_metrics"][key]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.003)
    ap.add_argument("--csv", default=str(ROOT / "results/exp1_sata/kpis.csv"))
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.csv)) if r["reused"] == "y"]
    rows.sort(key=lambda r: (r["dataset"], r["model"], int(r["label_pct"]), int(r["seed"])))
    bad, means = 0, {}
    print("| Dataset | Model | Labels | Seed | Earlier val / test | New val / test | Diff val / test | OK |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        src = earlier(r["run_id"], r["dataset"])
        val, test = float(r["val_score"]), float(r["test_score"])
        if not src:
            print(f"| {r['dataset']} | {r['model']} | {r['label_pct']}% | {r['seed']} | none found | {val:.4f} / {test:.4f} | | ? |")
            bad += 1
            continue
        name, v0, t0 = src[0]
        dv, dt = val - v0, test - t0
        ok = abs(dv) <= args.tol and abs(dt) <= args.tol
        bad += not ok
        means.setdefault((r["dataset"], r["model"], int(r["label_pct"])), []).append((t0, test))
        spread = "" if len(src) == 1 else f" (after training: {src[1][1]:.4f} / {src[1][2]:.4f})"
        print(f"| {r['dataset']} | {r['model']} | {r['label_pct']}% | {r['seed']} | {v0:.4f} / {t0:.4f}{spread} "
              f"| {val:.4f} / {test:.4f} | {dv:+.4f} / {dt:+.4f} | {'yes' if ok else 'NO'} |")
    print("\n| Mean test score over seeds | Earlier | Plan | New | OK |\n|---|---|---|---|---|")
    for (ds, model, pct), v in means.items():
        old, new = (sum(x) / len(v) for x in zip(*v))
        plan = PLAN.get((ds, model)) if pct == 10 else None
        ok = abs(new - (plan if plan is not None else old)) <= args.tol and len(v) == 3
        bad += not ok
        print(f"| {ds}, {model}, {pct}% (n={len(v)}) | {old:.4f} | {plan if plan is not None else '–'} | {new:.4f} | {'yes' if ok else 'NO'} |")
    print(f"\n{len(rows)} runs checked, {bad} outside ±{args.tol}")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
