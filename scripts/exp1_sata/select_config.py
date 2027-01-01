"""
Stage 5a decision: pick one merge configuration (A-D) for both datasets, from validation scores only.

    python scripts/exp1_sata/select_config.py

Rule of the plan: the fastest configuration (bf16, larger batch) whose validation score is within 1.0 pt of unmerged
24L LoRA r8 on both datasets (10% labels, seed 42). If none qualifies: the highest mean validation score.
"Fastest" over two datasets = lowest mean of (ms per image / ms per image of the unmerged model).

Writes results/exp1_sata/stage5a_choice.json and prints the table for the report.
"""

import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results/exp1_sata"
TOLERANCE = 0.010
SETTINGS = {"A": ("token", "8 12 16 20"), "B": ("token", "4 8 12 16 20"), "C": ("window", "8 12 16 20"), "D": ("window", "4 8 12 16 20")}
DATASETS = {"burn_scar": "Burn scars", "sa_crop": "SA-crop"}


def main():
    rows = [r for r in csv.DictReader(open(OUT / "kpis.csv")) if r["label_pct"] == "10" and r["seed"] == "42"]
    table, missing = {}, []
    for ds in DATASETS:
        ref = next(r for r in rows if r["dataset"] == ds and r["method"] == "none")
        for name, (mode, blocks) in SETTINGS.items():
            hit = [r for r in rows if r["dataset"] == ds and r["method"] == "sata_merge" and r["reduce_blocks"] == blocks
                   and json.loads(r["token_reduction"])["mode"] == mode and json.loads(r["token_reduction"])["scorer"] == "moran"
                   and r["adapter"] == "True" and abs(float(r["keep_ratio"]) - 0.4375) < 1e-9]
            if len(hit) != 1 or not hit[0]["ms_img_bsL_bf16"]:
                missing.append(f"{ds} {name}")
                continue
            val, ref_val = float(hit[0]["val_score"]), float(ref["val_score"])
            ms, ref_ms = float(hit[0]["ms_img_bsL_bf16"]), float(ref["ms_img_bsL_bf16"])
            table.setdefault(name, {"mode": mode, "blocks": blocks})[ds] = {
                "val": val, "ref_val": ref_val, "diff": val - ref_val, "ms": ms, "ref_ms": ref_ms, "relative_time": ms / ref_ms,
                "within_1pt": val >= ref_val - TOLERANCE}
    if missing:
        sys.exit(f"not finished yet: {missing}")
    for t in table.values():
        t["mean_relative_time"] = sum(t[d]["relative_time"] for d in DATASETS) / len(DATASETS)
        t["mean_val"] = sum(t[d]["val"] for d in DATASETS) / len(DATASETS)
        t["qualifies"] = all(t[d]["within_1pt"] for d in DATASETS)
    ok = [n for n in table if table[n]["qualifies"]]
    chosen = min(ok, key=lambda n: table[n]["mean_relative_time"]) if ok else max(table, key=lambda n: table[n]["mean_val"])
    reason = ("fastest configuration within 1.0 pt of unmerged 24L on both datasets" if ok
              else "no configuration is within 1.0 pt on both datasets; highest mean validation score")
    json.dump({"chosen": chosen, "reason": reason, "tolerance": TOLERANCE, "configs": table},
              open(OUT / "stage5a_choice.json", "w"), indent=1)

    print("| Config | Mode | Refresh at | " + " | ".join(f"{n}: val (vs 24L) | {n}: ms/img" for n in DATASETS.values()) + " | Within 1 pt on both |")
    print("|---|---|---|" + "---|" * (2 * len(DATASETS) + 1))
    first = next(iter(table.values()))
    print("| 24L, no merging | – | – | " + " | ".join(f"{first[d]['ref_val']:.4f} | {first[d]['ref_ms']:.2f}" for d in DATASETS) + " | – |")
    for n, t in table.items():
        b = "**" if n == chosen else ""
        print(f"| {b}{n}{b} | {t['mode']} | {t['blocks'].replace(' ', ', ')} | "
              + " | ".join(f"{t[d]['val']:.4f} ({100 * t[d]['diff']:+.2f} pt) | {t[d]['ms']:.2f}" for d in DATASETS)
              + f" | {'yes' if t['qualifies'] else 'no'} |")
    print(f"\nChosen: {chosen} ({reason})")


if __name__ == "__main__":
    main()
