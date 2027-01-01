"""
Write job manifests for scripts/eval_kpis.py --manifest (one JSON object per line).

    python scripts/exp1_sata/make_manifest.py reused --dataset burn    > burn_reused.jsonl
    python scripts/exp1_sata/make_manifest.py sweep  --dataset sacrop --chosen A > sacrop_sweep.jsonl

reused  existing checkpoints re-evaluated with the KPI harness: 24L LoRA r8 (both datasets) and
        24L + Exp 1B merge (burn scars), 1%, 10%, 25% and 100% labels, 3 seeds.
sweep   Stage 6: keep ratios {1.0 .. 0.25} at inference for every Stage 5b checkpoint and, post-hoc,
        for the plain 24L LoRA r8 checkpoints with moran and random scoring (10% and 100% labels, as planned).
--budgets 001 025 restricts either of them to some label budgets.
"""

import argparse
import glob
import json
import sys

CFG = "configs/exp1_sata"
OLD = "results/checkpoints"
NEW = "results/exp1_sata/checkpoints"
SEEDS = (42, 123, 456)
BUDGETS = ("001", "010", "025", "100")  # the plan has 10% and 100%; 1% and 25% were added on request
RATIOS = [1.0, 0.75, 0.6, 0.4375, 0.33, 0.25]
SWEEP_CSV = "results/exp1_sata/sweep.csv"
RANDOM = "model.params.token_reduction.scorer=random"
LORA = {("sacrop", b): f"{OLD}/sa_crop_ladder/sa5_teacher_lora_r8" for b in BUDGETS}
LORA.update({("burn", b): f"{OLD}/depth_merge/dm_24l_lora_r8" for b in BUDGETS})
LORA["burn", "010"] = f"{OLD}/kd_ladder/kd_teacher_lora_r8"  # same recipe; the depth/merge study reused it at 10%
EXP1B = f"{OLD}/depth_merge/dm_24l_exp1b"


def split(ds, seed, budget):
    root = "data/splits" if ds == "burn" else "data/splits/sa_crop"
    return f"{root}/seed_{seed}/split_{budget}pct.json"


def ckpt(prefix, seed, budget):
    hits = glob.glob(f"{prefix}_seed_{seed}_split_{budget}pct/**/*.ckpt", recursive=True)
    if len(hits) != 1:
        sys.exit(f"expected exactly one checkpoint for {prefix} seed {seed} {budget}%, found {hits}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["reused", "sweep"])
    ap.add_argument("--dataset", choices=["burn", "sacrop"], required=True)
    ap.add_argument("--chosen", help="config chosen in Stage 5a (sweep only)")
    ap.add_argument("--part", choices=["trained", "posthoc"], help="only one half of the sweep")
    ap.add_argument("--budgets", nargs="*", choices=BUDGETS, help="default: all for reused, 010 and 100 for sweep")
    args = ap.parse_args()
    budgets = args.budgets or (BUDGETS if args.what == "reused" else ("010", "100"))
    ds, jobs = args.dataset, []

    def add(cfg, prefix, seed, budget, model, **kw):
        jobs.append({"config": f"{CFG}/{ds}_{cfg}.yaml", "ckpt": ckpt(prefix, seed, budget),
                     "split_json": split(ds, seed, budget), "model": model, **kw})

    if args.what == "reused":
        for b in budgets:
            for s in SEEDS:
                add("lora24", LORA[ds, b], s, b, "24L LoRA r8", reused=True)
        for b in budgets if ds == "burn" else ():
            for s in SEEDS:
                add("sata_A", EXP1B, s, b, "24L + SATA-Merge A", reused=True)
    else:
        c = args.chosen or sys.exit("--chosen is required for the sweep")
        sweep = {"keep_ratios": RATIOS, "csv": SWEEP_CSV}
        if args.part != "posthoc":
            for b in budgets:
                main_prefix = EXP1B if (ds == "burn" and c == "A") else f"{NEW}/e1_{ds}_sata_{c}"
                for s in SEEDS:
                    add(f"sata_{c}", main_prefix, s, b, "trained moran", **sweep)
            for s in SEEDS if "010" in budgets else ():
                add(f"random_{c}", f"{NEW}/e1_{ds}_random_{c}", s, "010", "trained random", **sweep)
            for s in SEEDS if "010" in budgets else ():
                add(f"noadapter_{c}", f"{NEW}/e1_{ds}_noadapter_{c}", s, "010", "trained moran, no adapter", **sweep)
        if args.part != "trained":
            for scorer, over in (("moran", []), ("random", [RANDOM])):
                for b in budgets:
                    for s in SEEDS:
                        add(f"noadapter_{c}", LORA[ds, b], s, b, f"post-hoc {scorer}", tag=f"posthoc_{scorer}",
                            set=over, reused=True, **sweep)
    print("\n".join(json.dumps(j) for j in jobs))


if __name__ == "__main__":
    main()
