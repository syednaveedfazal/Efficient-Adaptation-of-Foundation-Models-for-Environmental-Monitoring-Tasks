"""
src/utils/kpi.py — Shared KPI code for scripts/eval_kpis.py and scripts/bench_kpis.py.

Nothing here knows about a specific token-reduction method: tokens are counted with hooks on the
encoder blocks, datasets come from the dataset registry, and models from the model registry.
Column definitions: docs/TOKEN_REDUCER_API.md, section "kpis.csv".
"""

from __future__ import annotations

import copy
import csv
import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import yaml

from src.utils.seg_eval import SegEvaluator, inner_band

OUT_DIR = Path(os.environ.get("KPI_OUT_DIR", "results/exp1_sata"))
KPI_CSV = OUT_DIR / "kpis.csv"
BENCH_JSON = OUT_DIR / "bench.json"
MAX_CLASSES = 5
AUTOCAST = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16, "fp16": torch.float16,
            "bf16": torch.bfloat16, "32": None, "fp32": None}

# ── columns of kpis.csv ──────────────────────────────────────────────────────
ID_COLS = ["run_id", "model", "method", "dataset", "label_pct", "seed", "keep_ratio", "reduce_blocks",
           "adapter", "reused", "token_reduction", "arch_key", "config", "ckpt", "eval_precision",
           "n_val", "n_test"]
_ACC = (["score", "miou", "crop_miou", "pixel_acc", "boundary_iou", "per_image_iou",
         "iou_small", "iou_medium", "iou_large"]
        + [f"{m}_c{c}" for m in ("iou", "precision", "recall", "f1", "boundary_iou") for c in range(MAX_CLASSES)])
ACC_COLS = [f"{part}_{m}" for part in ("val", "test") for m in _ACC]
TOKEN_COLS = ["tokens_per_block", "kept_token_ratio"]
TRAIN_COLS = ["train_time_s", "epochs_run", "best_epoch", "peak_train_vram_mb"]
EFF_COLS = (["gflops_total", "gflops_encoder", "bs_large"]
            + [f"{m}_{bs}_{p}" for bs in ("bs1", "bsL") for p in ("fp32", "bf16")
               for m in ("ms_img", "img_s", "peak_mem_mb")]
            + ["merge_overhead_ms_img_bs1", "merge_overhead_ms_img_bsL", "params_total", "params_trainable",
               "model_size_mb_fp16", "tf32_matmul", "gpu"])
COLUMNS = ID_COLS + ACC_COLS + TOKEN_COLS + EFF_COLS + TRAIN_COLS


# ── configs ──────────────────────────────────────────────────────────────────
def load_config(path: str, overrides: Iterable[str] = ()) -> dict:
    """Read a YAML config and apply `dotted.key=value` overrides (value parsed as YAML)."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or ():
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                raise KeyError(f"override {item!r}: {p!r} is not a section of {path}")
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def reduction_cfg(cfg: dict) -> dict:
    return dict(cfg["model"]["params"].get("token_reduction") or {})


def with_keep_ratio(cfg: dict, keep_ratio: float) -> dict:
    out = copy.deepcopy(cfg)
    out["model"]["params"]["token_reduction"]["keep_ratio"] = float(keep_ratio)
    return out


def arch_key(cfg: dict) -> str:
    """Identifies an architecture + input size: hash of the model section without the weights path."""
    m = copy.deepcopy(cfg["model"])
    m["params"].pop("weights_path", None)
    return hashlib.sha1(json.dumps(m, sort_keys=True).encode()).hexdigest()[:10]


def dataset_name(cfg: dict) -> str:
    return cfg["data"].get("name", "burn_scar")


def num_classes(cfg: dict) -> int:
    return int(cfg["model"]["params"]["num_classes"])


# ── data ─────────────────────────────────────────────────────────────────────
_SPLITS: Dict[tuple, tuple] = {}


def load_split(cfg: dict, which: str, limit: Optional[int] = None, num_workers: int = 4):
    """(images, masks) of the config's `val_json` or `test_json`, read once per process and kept in RAM."""
    from src.datasets.registry import build_datamodule

    path = cfg["data"][f"{which}_json"]
    key = (dataset_name(cfg), path, json.dumps(cfg["data"].get("class_remap")), limit)
    if key not in _SPLITS:
        dm = build_datamodule(dict(cfg["data"], val_json=path))
        dm.setup()
        ds = dm.val_ds
        with open(path) as f:
            n_expected = len(json.load(f)["scenes"])
        if len(ds) != n_expected:
            raise RuntimeError(f"{path}: {n_expected} scenes listed, {len(ds)} found")
        if limit is not None:
            ds = torch.utils.data.Subset(ds, range(limit))
            num_workers = 0
        dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=num_workers)
        xs, ys = zip(*dl)
        _SPLITS[key] = (torch.cat(xs), torch.cat(ys))
    return _SPLITS[key]


# ── models ───────────────────────────────────────────────────────────────────
def load_weights(model: torch.nn.Module, ckpt_path: str) -> None:
    """Load a full or slim Lightning checkpoint. Only frozen (pretrained) parameters may be absent."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [m for m in missing if m not in frozen]
    if bad or unexpected:
        raise RuntimeError(f"{ckpt_path} does not fit this config: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")


class TokenCounter:
    """Counts the tokens entering each encoder block, for any model with `encoder.blocks`."""

    def __init__(self, model: torch.nn.Module):
        blocks = getattr(getattr(model, "encoder", None), "blocks", None)
        self.n_blocks = len(blocks) if blocks is not None else 0
        self.sums = [0.0] * self.n_blocks
        self.images = 0
        self.full = 0
        self._handles = [b.register_forward_pre_hook(self._hook(i)) for i, b in enumerate(blocks or [])]

    def _hook(self, i):
        def hook(_mod, args):
            b, n = args[0].shape[:2]
            self.sums[i] += b * n
            self.full = max(self.full, n)
            if i == 0:
                self.images += b
        return hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    def result(self) -> dict:
        if not self.images:
            return {"tokens_per_block": "", "kept_token_ratio": ""}
        mean = [s / self.images for s in self.sums]
        runs: List[list] = []
        for m in mean:
            m = round(m, 1)
            if runs and runs[-1][0] == m:
                runs[-1][1] += 1
            else:
                runs.append([m, 1])
        return {"tokens_per_block": " ".join(f"{m:g}x{k}" for m, k in runs),
                "kept_token_ratio": round(sum(mean) / (len(mean) * self.full), 5)}


# ── accuracy ─────────────────────────────────────────────────────────────────
class KpiEvaluator:
    """Accumulates every accuracy KPI over a split. Scores are pooled over all pixels of the split."""

    def __init__(self, n_classes: int):
        self.C = n_classes
        self.cm = torch.zeros(n_classes, n_classes, dtype=torch.long)  # rows: ground truth, columns: prediction
        self.b_inter = torch.zeros(n_classes, dtype=torch.long)
        self.b_union = torch.zeros(n_classes, dtype=torch.long)
        self.per_image: List[float] = []
        self.n_images = 0
        # Burn-scar metrics of the depth/merge study (object size, per-image burn IoU), reused as is.
        self.binary = SegEvaluator() if n_classes == 2 else None

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """pred, gt: (B, H, W) class ids in 0 .. C-1."""
        B, C = pred.shape[0], self.C
        if int(gt.min()) < 0 or int(gt.max()) >= C:
            raise ValueError(f"labels outside 0..{C - 1}: min {int(gt.min())}, max {int(gt.max())}")
        img = torch.arange(B, device=pred.device).view(B, 1, 1)
        cms = torch.bincount((img * C * C + gt * C + pred).flatten(), minlength=B * C * C).view(B, C, C)
        self.cm += cms.sum(0).cpu()
        self.n_images += B
        for c in range(C):
            pb, gb = inner_band(pred == c), inner_band(gt == c)
            self.b_inter[c] += int((pb & gb).sum())
            self.b_union[c] += int((pb | gb).sum())
        if self.binary is not None:
            self.binary.update(pred, gt)
        else:
            inter = cms.diagonal(dim1=1, dim2=2).float()
            union = cms.sum(1).float() + cms.sum(2).float() - inter
            present = union > 0
            iou = torch.where(present, inter / union.clamp_min(1), torch.zeros_like(inter))
            self.per_image += (iou.sum(1) / present.sum(1).clamp_min(1)).tolist()

    def compute(self) -> Dict[str, float]:
        nan = float("nan")
        cm = self.cm.double()
        tp, gt_n, pr_n = cm.diagonal(), cm.sum(1), cm.sum(0)

        def div(a, b):
            return float(a) / float(b) if float(b) > 0 else nan

        out: Dict[str, float] = {}
        ious = [div(tp[c], gt_n[c] + pr_n[c] - tp[c]) for c in range(self.C)]
        bious = [div(self.b_inter[c], self.b_union[c]) for c in range(self.C)]
        for c in range(self.C):
            out[f"iou_c{c}"] = ious[c]
            out[f"precision_c{c}"] = div(tp[c], pr_n[c])
            out[f"recall_c{c}"] = div(tp[c], gt_n[c])
            out[f"f1_c{c}"] = div(2 * tp[c], gt_n[c] + pr_n[c])
            out[f"boundary_iou_c{c}"] = bious[c]
        out["miou"] = sum(ious) / self.C
        out["pixel_acc"] = div(tp.sum(), cm.sum())
        if self.binary is not None:
            b = self.binary.compute()
            out["score"] = ious[1]                 # burn IoU
            out["boundary_iou"] = bious[1]         # burn class, as in the depth/merge study
            out["per_image_iou"] = b["burn_iou_per_image"]
            for name in ("small", "medium", "large"):
                out[f"iou_{name}"] = b[f"iou_{name}"]
                out[f"n_scars_{name}"] = b[f"n_scars_{name}"]
        else:
            out["score"] = out["miou"]
            out["crop_miou"] = sum(ious[1:]) / (self.C - 1)
            out["boundary_iou"] = sum(bious) / self.C
            out["per_image_iou"] = sum(self.per_image) / max(1, len(self.per_image))
        return out


@contextmanager
def deterministic():
    """Deterministic CUDA kernels. Without them scatter_add sums in varying order, and that noise can swap
    near-tied tokens, so a merged model would not reproduce its own predictions exactly.
    Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the first CUDA call (scripts/eval_kpis.py does)."""
    prev = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])


@torch.no_grad()
def evaluate(model, data, n_classes: int, device, precision: str = "16-mixed", batch_size: int = 8):
    """Accuracy KPIs + confusion matrix + token counts of `model` on (images, masks)."""
    xs, ys = data
    dtype = AUTOCAST[precision]
    torch.manual_seed(0)  # fixes methods that draw random numbers at inference
    ev, tok = KpiEvaluator(n_classes), TokenCounter(model)
    model.eval()
    try:
        for i in range(0, len(xs), batch_size):
            x = xs[i:i + batch_size].to(device, non_blocking=True)
            y = ys[i:i + batch_size].to(device, non_blocking=True)
            with deterministic(), torch.autocast(device.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
                logits = model(x)
            if logits.shape[1] != n_classes:
                raise RuntimeError(f"model has {logits.shape[1]} output channels, expected {n_classes}")
            ev.update(logits.float().argmax(1), y)
    finally:
        tok.close()
    return ev.compute(), ev.cm.tolist(), tok.result(), ev.n_images


# ── training logs ────────────────────────────────────────────────────────────
def train_info(run_name: str, ckpt_path: str) -> dict:
    """Wall time, epochs, best epoch and peak VRAM of a run, from its metrics JSON and CSV log."""
    info = {c: "" for c in TRAIN_COLS}
    m = re.search(r"epoch=(\d+)", str(ckpt_path))
    if m:
        info["best_epoch"] = int(m.group(1))
    for base in (OUT_DIR, Path("results")):
        path = base / "metrics" / f"{run_name}.json"
        if path.exists():
            hw = json.load(open(path)).get("hardware", {})
            info["train_time_s"] = hw.get("training_duration_seconds", "")
            info["peak_train_vram_mb"] = hw.get("max_memory_allocated_mb", "")
            break
    for base in (OUT_DIR, Path("results")):
        logs = sorted((base / "logs" / run_name).glob("version_*/metrics.csv"),
                      key=lambda p: int(p.parent.name.split("_")[1]))
        if logs:
            # Epochs that trained: the validation passes after training log one extra epoch index.
            with open(logs[-1]) as f:
                epochs = {int(float(r["epoch"])) for r in csv.DictReader(f)
                          if r.get("epoch") and any(v for k, v in r.items() if k and k.startswith("train/"))}
            if epochs:
                info["epochs_run"] = max(epochs) + 1
            break
    return info


def run_name_from_ckpt(ckpt_path: str) -> str:
    """Run directory = the path component just before the 'epoch=…' part."""
    parts = Path(ckpt_path).parts
    for i, part in enumerate(parts):
        if part.startswith("epoch="):
            return parts[i - 1]
    return Path(ckpt_path).parent.name


# ── CSV / JSON files shared by parallel jobs ─────────────────────────────────
class _Locked:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(str(path) + ".lock", "w")

    def __enter__(self):
        fcntl.flock(self._f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        self._f.close()


def read_rows(path: Path) -> List[dict]:
    if not Path(path).exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _write_rows(rows: List[dict], path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in COLUMNS} for r in rows)
    tmp.replace(path)


def upsert_rows(new: List[dict], path: Path = KPI_CSV) -> None:
    """Append rows; a row with an existing run_id replaces the old one."""
    path = Path(path)
    with _Locked(path):
        ids = {r["run_id"] for r in new}
        _write_rows([r for r in read_rows(path) if r["run_id"] not in ids] + new, path)


def efficiency_columns(bench: Optional[dict]) -> dict:
    """Bench entry of one architecture -> columns of kpis.csv (empty when not measured yet)."""
    if not bench:
        return {}
    out = {k: bench.get(k, "") for k in ("gflops_total", "gflops_encoder", "params_total", "params_trainable",
                                         "model_size_mb_fp16", "tf32_matmul", "gpu", "bs_large")}
    for bs in ("bs1", "bsL"):
        for p in ("fp32", "bf16"):
            r = bench.get(f"{bs}_{p}")
            if r:
                out[f"ms_img_{bs}_{p}"] = r["ms_per_img"]
                out[f"img_s_{bs}_{p}"] = r["img_per_s"]
                out[f"peak_mem_mb_{bs}_{p}"] = r["peak_vram_mb"]
        out[f"merge_overhead_ms_img_{bs}"] = bench.get(f"merge_overhead_ms_img_{bs}", "")
    return out


def read_bench(path: Path = BENCH_JSON) -> dict:
    return json.load(open(path)) if Path(path).exists() else {"archs": {}}


def save_bench(key: str, entry: dict, path: Path = BENCH_JSON) -> None:
    """Merge one architecture's measurements into bench.json (file-locked)."""
    path = Path(path)
    with _Locked(path):
        data = read_bench(path)
        data["archs"][key] = {**data["archs"].get(key, {}), **entry}
        tmp = Path(str(path) + ".tmp")
        json.dump(data, open(tmp, "w"), indent=1)
        tmp.replace(path)


def fill_efficiency(csv_paths: Iterable[Path], bench_path: Path = BENCH_JSON) -> None:
    """Copy the bench results into every CSV row of the same architecture."""
    archs = read_bench(bench_path)["archs"]
    for path in map(Path, csv_paths):
        if not path.exists():
            continue
        with _Locked(path):
            rows = read_rows(path)
            for r in rows:
                r.update(efficiency_columns(archs.get(r["arch_key"])))
            _write_rows(rows, path)
