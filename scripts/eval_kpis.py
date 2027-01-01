"""
scripts/eval_kpis.py — Accuracy KPIs of a checkpoint on val and test, one CSV row per model and run.

    python scripts/eval_kpis.py --config configs/exp1_sata/burn_sata_A.yaml --ckpt <file.ckpt> \
        --split_json data/splits/seed_42/split_010pct.json --model "24L + SATA-Merge"

Works for every model in the registry and every TokenReducer: nothing here is method-specific.
Rows go to results/exp1_sata/kpis.csv (a row with the same run_id is replaced), the full confusion
matrices to results/exp1_sata/evals/<run_id>.json. Efficiency columns are filled from bench.json when
scripts/bench_kpis.py has measured the architecture.

Token-budget sweep (evaluation only), written to a separate CSV:
    ... --keep_ratios 1.0 0.75 0.6 0.4375 0.33 0.25 --csv results/exp1_sata/sweep.csv

Several checkpoints in one process (data and models are loaded once):
    python scripts/eval_kpis.py --manifest jobs.jsonl      # one JSON object per line, same keys as the flags
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic CUDA matmul, see kpi.deterministic

import torch  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.models.registry import build_model  # noqa: E402
from src.utils import kpi  # noqa: E402

DEFAULTS = {"split_json": None, "model": None, "reused": False, "set": [], "keep_ratios": None,
            "csv": str(kpi.KPI_CSV), "tag": "", "precision": "16-mixed", "batch_size": None}


class Evaluator:
    def __init__(self, device: torch.device, num_workers: int = 4):
        self.device = device
        self.num_workers = num_workers
        self._built = (None, None)  # (key, model): consecutive jobs on one architecture reuse the model

    def model(self, cfg: dict) -> torch.nn.Module:
        key = kpi.arch_key(cfg)
        if self._built[0] != key:
            self._built = (None, None)
            torch.cuda.empty_cache()
            self._built = (key, build_model(cfg["model"]).to(self.device))
        return self._built[1]

    def run(self, job: dict) -> list:
        job = {**DEFAULTS, **job}
        cfg = kpi.load_config(job["config"], job["set"])
        n_cls = kpi.num_classes(cfg)
        model = self.model(cfg)
        kpi.load_weights(model, job["ckpt"])
        data = {w: kpi.load_split(cfg, w, num_workers=self.num_workers) for w in ("val", "test")}
        batch = int(job["batch_size"] or (4 if data["test"][0].shape[-1] > 256 else 32))

        ratios = job["keep_ratios"]
        base_ratio = kpi.reduction_cfg(cfg).get("keep_ratio")
        rows = []
        for ratio in (ratios if ratios else [None]):
            run_cfg = cfg if ratio is None else kpi.with_keep_ratio(cfg, ratio)
            if ratio is not None:
                model.reducer.set_keep_ratio(ratio)
            t0 = time.time()
            res = {w: kpi.evaluate(model, data[w], n_cls, self.device, job["precision"], batch) for w in data}
            rows.append(self._row(job, run_cfg, res, ratio))
            r = rows[-1]
            print(f"{r['run_id']:80s} val {r['val_score']:.4f} test {r['test_score']:.4f} "
                  f"tokens {r['tokens_per_block']} ({time.time() - t0:.1f} s)", flush=True)
        if ratios and base_ratio is not None:
            model.reducer.set_keep_ratio(base_ratio)
        kpi.upsert_rows(rows, job["csv"])
        return rows

    def _row(self, job: dict, cfg: dict, res: dict, ratio) -> dict:
        split = json.load(open(job["split_json"])) if job["split_json"] else {}
        run_name = kpi.run_name_from_ckpt(job["ckpt"])
        red = kpi.reduction_cfg(cfg)
        run_id = run_name + (f"@{job['tag']}" if job["tag"] else "") + (f"@keep{ratio:g}" if ratio is not None else "")
        row = {
            "run_id": run_id, "model": job["model"] or cfg.get("run_tag") or cfg["model"]["name"],
            "method": red.get("method", "none"), "dataset": kpi.dataset_name(cfg),
            "label_pct": round(100 * float(split["budget"])) if "budget" in split else "",
            "seed": split.get("seed", cfg.get("seed", "")),
            "keep_ratio": red.get("keep_ratio", 1.0) if red.get("method", "none") != "none" else 1.0,
            "reduce_blocks": " ".join(map(str, red.get("blocks", []))),
            "adapter": bool((cfg["model"]["params"].get("adapter") or {}).get("spatial_conv", False)),
            "reused": "y" if job["reused"] else "n", "token_reduction": json.dumps(red, sort_keys=True),
            "arch_key": kpi.arch_key(cfg), "config": job["config"], "ckpt": job["ckpt"],
            "eval_precision": job["precision"], "n_val": res["val"][3], "n_test": res["test"][3],
        }
        for part in ("val", "test"):
            for name, value in res[part][0].items():
                col = f"{part}_{name}"
                if col in kpi.COLUMNS:
                    row[col] = round(value, 6)
        row.update(res["test"][2])
        row.update(kpi.train_info(run_name, job["ckpt"]))
        row.update(kpi.efficiency_columns(kpi.read_bench()["archs"].get(row["arch_key"])))
        out = kpi.OUT_DIR / "evals" / f"{run_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"run_id": run_id, "config": job["config"], "overrides": job["set"], "ckpt": job["ckpt"],
                   "token_reduction": red,
                   "confusion_matrix_note": "rows = ground truth, columns = prediction, pixel counts",
                   **{p: {"metrics": res[p][0], "confusion_matrix": res[p][1]} for p in res}},
                  open(out, "w"), indent=1)
        return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="JSON-lines file with one job per line")
    ap.add_argument("--config")
    ap.add_argument("--ckpt")
    ap.add_argument("--split_json", help="training split of the run (gives label %% and seed)")
    ap.add_argument("--model", help="model label in the CSV")
    ap.add_argument("--reused", action="store_true", help="mark the row as a reused checkpoint")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. model.params.token_reduction.scorer=random")
    ap.add_argument("--keep_ratios", nargs="*", type=float, help="evaluate at several token budgets")
    ap.add_argument("--csv", default=str(kpi.KPI_CSV))
    ap.add_argument("--tag", default="", help="appended to run_id, to keep variants of one checkpoint apart")
    ap.add_argument("--precision", default="16-mixed", choices=["16-mixed", "bf16-mixed", "32"])
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    if args.manifest:
        jobs = [json.loads(line) for line in open(args.manifest) if line.strip()]
    else:
        if not (args.config and args.ckpt):
            ap.error("--config and --ckpt are required without --manifest")
        jobs = [{k: v for k, v in vars(args).items() if k not in ("manifest", "num_workers")}]
    ev = Evaluator(torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.num_workers)
    for job in jobs:
        ev.run(job)


if __name__ == "__main__":
    main()
