"""
scripts/eval_full.py — Re-evaluate a trained checkpoint on val (dev) and test with the
full metric set of the depth/merge study, and upsert one row into
results/depth_merge/all_runs.csv.

    python scripts/eval_full.py --ckpt <lightning .ckpt> --split_json data/splits/seed_42/split_010pct.json \
        --model "24L LoRA r8" --k 24 --schedule none --reused y

The model config is taken from the checkpoint's saved hyper-parameters (exactly what
was trained). Val = data/splits/val_dev.json (132 scenes, used for selection),
test = data/splits/val_test.json (132 scenes, reported only). Inference runs under
fp16 autocast by default, matching the `16-mixed` precision used in training/selection.
"""

import argparse
import csv
import fcntl
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.datasets.burn_scar import BurnScarDataset  # noqa: E402
from src.training.module import build_module  # noqa: E402
from src.utils.seg_eval import SegEvaluator  # noqa: E402

VAL_JSON = "data/splits/val_dev.json"
TEST_JSON = "data/splits/val_test.json"
CSV_PATH = Path("results/depth_merge/all_runs.csv")
METRICS = [
    "burn_iou_pooled", "burn_iou_per_image", "burn_precision", "burn_recall", "miou",
    "pixel_acc", "boundary_iou", "iou_small", "iou_medium", "iou_large",
]
COLUMNS = (
    ["run_name", "model", "k", "merge_schedule", "label_pct", "seed", "reused",
     "epochs_run", "best_epoch", "train_time_s", "peak_train_vram_mb"]
    + [f"val_{m}" for m in METRICS]
    + [f"test_{m}" for m in METRICS]
    + ["ckpt_path", "config", "eval_precision", "n_val", "n_test", "eval_time_s"]
)


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["hyper_parameters"]
    cfg = dict(cfg)
    cfg["distill"] = False  # teacher is not needed for evaluation
    module = build_module(cfg)
    sd = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("_teacher")}
    if ckpt.get("slim_checkpoint"):
        module.on_load_checkpoint(ckpt)  # verifies only frozen (pretrained) params are absent
        module.load_state_dict(sd, strict=False)
    else:
        module.load_state_dict(sd, strict=True)
    module.to(device).eval()
    return module, cfg, ckpt


@torch.no_grad()
def evaluate(model, cfg, scene_json: str, device, precision: str, batch_size: int = 4, num_workers: int = 4):
    with open(scene_json) as f:
        ids = json.load(f)["scenes"]
    ds = BurnScarDataset(cfg["data"]["raw_dir"], split="validation",
                         stats_path=cfg["data"]["stats_path"], scene_ids=ids)
    assert len(ds) == len(ids) == 132, f"{scene_json}: expected 132 scenes, got {len(ds)}"
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                     num_workers=num_workers, pin_memory=True)
    ev = SegEvaluator()
    dtype = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16}.get(precision)
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None and device.type == "cuda"):
            logits = model(x)
        ev.update(logits.float().argmax(1), y)
    return ev.compute()


def train_info(run_name: str, ckpt_path: str) -> dict:
    info = {"epochs_run": "", "best_epoch": "", "train_time_s": "", "peak_train_vram_mb": ""}
    mpath = Path("results/metrics") / f"{run_name}.json"
    if mpath.exists():
        m = json.load(open(mpath))
        hw = m.get("hardware", {})
        info["train_time_s"] = hw.get("training_duration_seconds", "")
        info["peak_train_vram_mb"] = hw.get("max_memory_allocated_mb", "")
        tr = m.get("training", {})
        if tr.get("epochs_run") is not None:
            info["epochs_run"] = tr["epochs_run"]
    m = re.search(r"epoch=(\d+)", str(ckpt_path))
    if m:
        info["best_epoch"] = int(m.group(1))
    if info["epochs_run"] == "":
        logs = sorted(Path("results/logs", run_name).glob("version_*/metrics.csv"),
                      key=lambda p: int(p.parent.name.split("_")[1]))
        if logs:
            epochs = set()
            with open(logs[-1]) as f:
                for row in csv.DictReader(f):
                    if row.get("epoch") not in (None, ""):
                        epochs.add(int(float(row["epoch"])))
            if epochs:
                info["epochs_run"] = max(epochs) + 1
    return info


def run_name_from_ckpt(ckpt_path: str) -> str:
    """Run directory = the path component just before the 'epoch=…' part."""
    parts = Path(ckpt_path).parts
    for i, part in enumerate(parts):
        if part.startswith("epoch="):
            return parts[i - 1]
    return Path(ckpt_path).parent.name


def upsert_csv(row: dict, path: Path = CSV_PATH) -> None:
    """Replace the row with the same run_name (or append); file-locked for parallel jobs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _upsert_unlocked(row, path)


def _upsert_unlocked(row: dict, path: Path) -> None:
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["run_name"] != row["run_name"]]
    rows.append({c: row.get(c, "") for c in COLUMNS})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split_json", required=True, help="training split of the run (for label %% / seed)")
    ap.add_argument("--run_name", default=None, help="defaults to the checkpoint's parent directory name")
    ap.add_argument("--model", required=True, help="model label for the CSV, e.g. '24L LoRA r8'")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--schedule", default="none")
    ap.add_argument("--reused", choices=["y", "n"], default="n")
    ap.add_argument("--precision", default="16-mixed", choices=["16-mixed", "bf16-mixed", "32"])
    ap.add_argument("--no_csv", action="store_true")
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model, cfg, _ = load_model(args.ckpt, device)
    res = {
        "val": evaluate(model, cfg, VAL_JSON, device, args.precision),
        "test": evaluate(model, cfg, TEST_JSON, device, args.precision),
    }
    split = json.load(open(args.split_json))
    run_name = args.run_name or run_name_from_ckpt(args.ckpt)
    row = {
        "run_name": run_name, "model": args.model, "k": args.k, "merge_schedule": args.schedule,
        "label_pct": round(100 * float(split["budget"])), "seed": split["seed"], "reused": args.reused,
        "ckpt_path": str(Path(args.ckpt).resolve()), "config": cfg.get("run_tag") or cfg["model"]["name"],
        "eval_precision": args.precision, "n_val": res["val"]["n_images"], "n_test": res["test"]["n_images"],
        "eval_time_s": round(time.time() - t0, 1),
    }
    row.update(train_info(run_name, args.ckpt))
    for part in ("val", "test"):
        for m in METRICS:
            row[f"{part}_{m}"] = round(res[part][m], 6)

    out_json = Path(args.out_json) if args.out_json else Path("results/depth_merge/evals") / f"{run_name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"row": row, "full": res}, open(out_json, "w"), indent=2)
    if not args.no_csv:
        upsert_csv(row)
    print(json.dumps({k: row[k] for k in ("run_name", "val_burn_iou_pooled", "test_burn_iou_pooled")}))


if __name__ == "__main__":
    main()
